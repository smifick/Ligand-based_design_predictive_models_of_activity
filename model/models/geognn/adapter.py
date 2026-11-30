"""Scikit-learn adapter for the original PaddleHelix GEM / GeoGNN."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted

from model.evalution.evalution import regression_metrics

from .graphs import smiles_to_graph
from .runtime import build_runtime


class GeoGNNRegressor(RegressorMixin, BaseEstimator):
    def __init__(
        self, *, paddlehelix_path=None, checkpoint=None, epochs=30, batch_size=32,
        workers=4, conformers=10, learning_rate=0.001, dropout=0.2,
        random_state=67, device="cpu", smiles_col="std_smiles",
    ):
        self.paddlehelix_path = paddlehelix_path
        self.checkpoint = checkpoint
        self.epochs = epochs
        self.batch_size = batch_size
        self.workers = workers
        self.conformers = conformers
        self.learning_rate = learning_rate
        self.dropout = dropout
        self.random_state = random_state
        self.device = device
        self.smiles_col = smiles_col

    def _smiles(self, X):
        if hasattr(X, "columns"):
            X = X[self.smiles_col]
        smiles = np.asarray(X, dtype=object)
        if smiles.ndim == 2 and smiles.shape[1] == 1:
            smiles = smiles[:, 0]
        if smiles.ndim != 1:
            raise ValueError("GeoGNN expects a one-dimensional sequence of SMILES")
        if any(not isinstance(value, str) or not value.strip() for value in smiles):
            raise ValueError("GeoGNN requires nonempty SMILES strings")
        return smiles

    _graph_builder = staticmethod(smiles_to_graph)

    def _prepare_graphs(self, smiles):
        pending = list(dict.fromkeys(value for value in smiles if value not in self._graph_cache))
        if not pending:
            return
        featurize = partial(
            self._graph_builder, conformers=self.conformers, random_state=self.random_state
        )
        fallbacks = 0
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            for count, (value, (graph, used_2d)) in enumerate(zip(pending, pool.map(featurize, pending)), 1):
                self._graph_cache[value] = graph
                fallbacks += used_2d
                if count % 500 == 0 or count == len(pending):
                    print(f"GeoGNN: prepared {count}/{len(pending)} molecular graphs", flush=True)
        if fallbacks:
            print(f"GeoGNN: used 2D fallback for {fallbacks}/{len(pending)} SMILES", flush=True)

    def _batches(self, smiles, indices, collate):
        for start in range(0, len(indices), self.batch_size):
            batch = indices[start:start + self.batch_size]
            atoms, angles = collate([self._graph_cache[smiles[i]] for i in batch])
            yield atoms.tensor(), angles.tensor(), batch

    def _predict(self, paddle, model, collate, smiles):
        model.eval()
        with paddle.no_grad():
            predictions = [
                model(atoms, angles).numpy().reshape(-1)
                for atoms, angles, _ in self._batches(smiles, np.arange(len(smiles)), collate)
            ]
        return np.concatenate(predictions) if predictions else np.empty(0, dtype=np.float32)

    def fit(self, X, y, *, validation_data=None, on_validation=None):
        if min(self.epochs, self.batch_size, self.workers, self.conformers) < 1:
            raise ValueError("epochs, batch_size, workers and conformers must be positive")
        smiles = self._smiles(X)
        targets = np.asarray(y, dtype=np.float32)
        if targets.shape != (len(smiles),) or not targets.size or not np.isfinite(targets).all():
            raise ValueError("Expected one finite pIC50 per training SMILES")
        import paddle

        paddle.set_device(self.device)
        paddle.seed(self.random_state)
        rng = np.random.default_rng(self.random_state)
        paddle, model, encoder, collate = build_runtime(self.paddlehelix_path, self.dropout)
        if self.checkpoint:
            weights = paddle.load(str(self.checkpoint))
            expected = encoder.state_dict()
            if set(weights) != set(expected) or any(
                tuple(weights[key].shape) != tuple(value.shape) for key, value in expected.items()
            ):
                raise ValueError("The checkpoint must match the original GeoGNN encoder")
            encoder.set_state_dict(weights)
            print(f"GeoGNN: loaded encoder checkpoint {self.checkpoint}", flush=True)

        self._graph_cache = {}
        self._prepare_graphs(smiles)
        if validation_data is not None:
            val_smiles = self._smiles(validation_data[0])
            val_y = np.asarray(validation_data[1], dtype=np.float32)
            if val_y.shape != (len(val_smiles),) or not val_y.size or not np.isfinite(val_y).all():
                raise ValueError("Expected one finite pIC50 per validation SMILES")
            self._prepare_graphs(val_smiles)

        mean, scale = float(targets.mean()), float(targets.std()) or 1.0
        scaled_targets = (targets - mean) / scale
        optimizer = paddle.optimizer.Adam(learning_rate=self.learning_rate, parameters=model.parameters())
        best_mae, best_state, best_epoch = np.inf, None, self.epochs
        self.validation_history_ = []
        for epoch in range(1, self.epochs + 1):
            model.train()
            for atoms, angles, batch in self._batches(smiles, rng.permutation(len(smiles)), collate):
                target = paddle.to_tensor(scaled_targets[batch, None])
                loss = paddle.nn.functional.l1_loss(model(atoms, angles), target)
                loss.backward()
                optimizer.step()
                optimizer.clear_grad()
            if validation_data is not None:
                estimates = self._predict(paddle, model, collate, val_smiles) * scale + mean
                metrics = regression_metrics(val_y, estimates)
                self.validation_history_.append(metrics)
                if metrics["mae"] < best_mae:
                    best_mae, best_epoch = metrics["mae"], epoch
                    best_state = {key: value.numpy().copy() for key, value in model.state_dict().items()}
                if on_validation is not None:
                    on_validation(epoch, metrics.copy())

        if best_state is None:
            best_state = {key: value.numpy().copy() for key, value in model.state_dict().items()}
        model.set_state_dict({key: paddle.to_tensor(value) for key, value in best_state.items()})
        self._predict_runtime = (paddle, model, collate)
        self.model_state_ = best_state
        self.best_epoch_ = best_epoch
        self.target_mean_ = mean
        self.target_scale_ = scale
        return self

    def predict(self, X):
        check_is_fitted(self, "model_state_")
        smiles = self._smiles(X)
        if not hasattr(self, "_predict_runtime"):
            import paddle

            paddle.set_device(self.device)
            paddle, model, _, collate = build_runtime(self.paddlehelix_path, self.dropout)
            model.set_state_dict({key: paddle.to_tensor(value) for key, value in self.model_state_.items()})
            self._predict_runtime = (paddle, model, collate)
            self._graph_cache = {}
        paddle, model, collate = self._predict_runtime
        self._prepare_graphs(smiles)
        return self._predict(paddle, model, collate, smiles) * self.target_scale_ + self.target_mean_

    def __getstate__(self):
        state = super().__getstate__()
        state.pop("_predict_runtime", None)
        state.pop("_graph_cache", None)
        return state
