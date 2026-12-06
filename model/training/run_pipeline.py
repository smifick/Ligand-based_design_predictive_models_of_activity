from model.pipeline import build_pipeline
from model.models.RGMPNN import RGMPNNRegressor
from model.models.geognn import GeoGNNRegressor
from model.models.geometric_pair_gnn import GeometricPairGNNRegressor
from model.models.geometric_pair_gnn.evaluation import evaluate_splits
from model.data.loader import get_xy
from model.evalution import calculate_metrics


def run_pipeline(config, train, val, test, *, on_validation=None):
    pipeline = build_pipeline(config)
    model = pipeline.named_steps["model"]
    feature_kwargs = {}
    if isinstance(model, GeometricPairGNNRegressor):
        feature_kwargs["feature_columns"] = [model.smiles_col]

    X_train, y_train = get_xy(train, **feature_kwargs)
    X_val, y_val = get_xy(val, **feature_kwargs)
    fit_params = {}
    if isinstance(model, (RGMPNNRegressor, GeoGNNRegressor, GeometricPairGNNRegressor)):
        fit_params["model__validation_data"] = (X_val, y_val)
        fit_params["model__on_validation"] = on_validation
    pipeline.fit(X_train, y_train, **fit_params)

    if isinstance(model, GeometricPairGNNRegressor):
        metrics, predictions, targets, pipeline.row_results_ = evaluate_splits(
            pipeline, {"train": train, "val": val, "test": test},
        )
        return pipeline, metrics, predictions, targets

    X_test, y_test = get_xy(test)
    predictions = {
        'train': pipeline.predict(X_train),
        'val': pipeline.predict(X_val),
        'test': pipeline.predict(X_test)
    }
    targets = {
        'train': y_train,
        'val': y_val,
        'test': y_test,
    }
    metrics = calculate_metrics(targets, predictions)

    return pipeline, metrics, predictions, targets
