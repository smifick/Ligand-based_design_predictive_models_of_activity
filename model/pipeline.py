from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from model.models import create_model
from model.feature import SmilesToFingerprint


_DESCRIPTOR_RUNTIME = ("smiles_col", "n_jobs", "on_error", "verbose")
SMILES_MODELS = {"rg_mpnn", "geognn", "geognn_paddle", "geometric_pair_gnn"}


def build_pipeline(config):

    #preprocessing = ... - препроцессинг данных, конфигурируемый датасет

    descriptor_config = config["descriptor"]
    raw = dict(descriptor_config["config"])
    runtime = {key: raw.pop(key) for key in _DESCRIPTOR_RUNTIME if key in raw}

    descriptor = SmilesToFingerprint(
        fp_type=descriptor_config["name"],
        fp_params=raw,
        **runtime,
    )

    model_config = config["model"]
    if model_config["name"].lower().removeprefix("gs") in SMILES_MODELS:
        if descriptor_config["name"] != "identity":
            raise ValueError(f"{model_config['name']} requires descriptor='identity' to receive SMILES")

    model = create_model(model_config)

    return Pipeline([
        #('preprocessing', preprocessing)
        ("descriptor", descriptor),
        ("model", model),

        ]
    )
