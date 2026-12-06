import pandas as pd
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"
FEATURE_COLUMNS = ["std_smiles"]
TARGET_COLUMN = "pIC50"


def load_data(data_dir: str = DATA_DIR):
    data_dir = Path(data_dir)
    data = pd.read_excel(data_dir / 'egfr_qsar_dataset_all.xlsx')

    train = data[data['split'] == 'train'].copy()
    valid = data[data['split'] == 'val'].copy()
    test = data[data['split'] == 'test'].copy()

    return train, valid, test

def get_xy(data, feature_columns=FEATURE_COLUMNS):
    x = data[feature_columns].copy()
    y = data[TARGET_COLUMN].to_numpy()

    return x, y


def get_pipeline_xy(pipeline, data):
    """Keep EGFR molecule IDs available to the descriptor when present."""
    descriptor = getattr(pipeline, "named_steps", {}).get("descriptor")
    if getattr(descriptor, "fp_type", None) != "egfr_fingerprint":
        return get_xy(data)

    feature_columns = [descriptor.smiles_col]
    id_col = (descriptor.fp_params or {}).get("molecule_id_col")
    if id_col and id_col in data.columns and id_col not in feature_columns:
        feature_columns.append(id_col)
    return get_xy(data, feature_columns=feature_columns)
