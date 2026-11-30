"""Scikit-learn estimator for native PyTorch GeoGNN training."""
import numpy as np
from sklearn.utils.validation import check_is_fitted

from model.evalution.evalution import regression_metrics

from .adapter import GeoGNNRegressor


class TorchGeoGNNRegressor(GeoGNNRegressor):
    @staticmethod
    def _graph_builder(*args, **kwargs):
        from .network import smiles_to_graph

        return smiles_to_graph(*args, **kwargs)

    def _batches(self, smiles, indices):
        from torch_geometric.data import Batch

        for start in range(0, len(indices), self.batch_size):
            batch = indices[start:start + self.batch_size]
            atoms, bonds = zip(*(self._graph_cache[smiles[i]] for i in batch))
            yield Batch.from_data_list(list(atoms)).to(self.device), Batch.from_data_list(list(bonds)).to(self.device), batch

    def _predict(self, model, smiles):
        import torch

        model.eval()
        with torch.inference_mode():
            predictions = [
                model(atoms, bonds).cpu().numpy().reshape(-1)
                for atoms, bonds, _ in self._batches(smiles, np.arange(len(smiles)))
            ]
        return np.concatenate(predictions) if predictions else np.empty(0, dtype=np.float32)

    def fit(self, X, y, *, validation_data=None, on_validation=None):
        if min(self.epochs, self.batch_size, self.workers, self.conformers) < 1:
            raise ValueError("epochs, batch_size, workers and conformers must be positive")
        smiles = self._smiles(X)
        targets = np.asarray(y, dtype=np.float32)
        if targets.shape != (len(smiles),) or not targets.size or not np.isfinite(targets).all():
            raise ValueError("Expected one finite pIC50 per training SMILES")
        if self.checkpoint is not None:
            raise ValueError("The PyG GeoGNN trains from scratch. Use geognn_paddle for Paddle checkpoints.")
        import torch
        from .network import GeoGNN

        rng = np.random.default_rng(self.random_state)
        torch.manual_seed(self.random_state)
        model = GeoGNN(self.dropout).to(self.device)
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
        optimizer = torch.optim.Adam(model.parameters(), lr=self.learning_rate)
        best_mae, best_state, best_epoch = np.inf, None, self.epochs
        self.validation_history_ = []
        for epoch in range(1, self.epochs + 1):
            model.train()
            for atoms, angles, batch in self._batches(smiles, rng.permutation(len(smiles))):
                target = torch.as_tensor(scaled_targets[batch, None], device=self.device)
                optimizer.zero_grad()
                loss = torch.nn.functional.l1_loss(model(atoms, angles), target)
                loss.backward()
                optimizer.step()
            if validation_data is not None:
                estimates = self._predict(model, val_smiles) * scale + mean
                metrics = regression_metrics(val_y, estimates)
                self.validation_history_.append(metrics)
                if metrics["mae"] < best_mae:
                    best_mae, best_epoch = metrics["mae"], epoch
                    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                if on_validation is not None:
                    on_validation(epoch, metrics.copy())

        if best_state is None:
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        model.load_state_dict(best_state)
        self._predict_runtime = model
        self.model_state_ = best_state
        self.best_epoch_ = best_epoch
        self.target_mean_ = mean
        self.target_scale_ = scale
        return self

    def predict(self, X):
        check_is_fitted(self, "model_state_")
        smiles = self._smiles(X)
        if not hasattr(self, "_predict_runtime"):
            from .network import GeoGNN

            model = GeoGNN(self.dropout).to(self.device)
            model.load_state_dict(self.model_state_)
            self._predict_runtime = model
            self._graph_cache = {}
        self._prepare_graphs(smiles)
        return self._predict(self._predict_runtime, smiles) * self.target_scale_ + self.target_mean_
