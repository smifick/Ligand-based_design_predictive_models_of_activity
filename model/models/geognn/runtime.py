"""Load the original PaddleHelix encoder, regression head and graph collator."""
import json
import os
from pathlib import Path
import sys


def build_runtime(paddlehelix_path, dropout):
    default_root = Path(__file__).resolve().parents[3] / "data/weights/paddlehelix"
    root = Path(paddlehelix_path or os.environ.get("PADDLEHELIX_PATH") or default_root).resolve()
    gem = root / "apps/pretrained_compound/ChemRL/GEM"
    if not (gem / "model_configs/geognn_l8.json").is_file():
        raise ValueError(
            f"Original GEM source not found in {gem}. "
            "Set paddlehelix_path or PADDLEHELIX_PATH to a PaddleHelix checkout."
        )
    for directory in (root, gem):
        if str(directory) not in sys.path:
            sys.path.insert(0, str(directory))
    import paddle
    try:
        import pgl
    except ModuleNotFoundError as exc:
        if exc.name != "pgl":
            raise
        raise ModuleNotFoundError(
            "GeoGNN requires PGL in the Python environment running training."
        ) from exc
    from rdkit.Chem import rdchem
    from pahelix.model_zoo.gem_model import GeoGNNModel
    from pahelix.utils.compound_tools import CompoundKit
    from src.featurizer import DownstreamCollateFn
    from src.model import DownstreamModel

    # Match the embedding indices of the published 2022 encoder weights.
    CompoundKit.atom_vocab_dict["chiral_tag"] = [
        rdchem.ChiralType.CHI_UNSPECIFIED, rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
        rdchem.ChiralType.CHI_TETRAHEDRAL_CCW, rdchem.ChiralType.CHI_OTHER,
    ]
    CompoundKit.atom_vocab_dict["hybridization"] = [
        getattr(rdchem.HybridizationType, name)
        for name in ("UNSPECIFIED", "S", "SP", "SP2", "SP3", "SP3D", "SP3D2", "OTHER")
    ]
    configs = gem / "model_configs"
    encoder_config = json.loads((configs / "geognn_l8.json").read_text(encoding="utf-8"))
    head_config = json.loads((configs / "down_mlp2.json").read_text(encoding="utf-8"))
    encoder_config["dropout_rate"] = dropout
    head_config.update(dropout_rate=dropout, task_type="regr", num_tasks=1)
    encoder = GeoGNNModel(encoder_config)
    collate = DownstreamCollateFn(
        **{name: encoder_config[name] for name in (
            "atom_names", "bond_names", "bond_float_names", "bond_angle_float_names"
        )},
        task_type="regr",
        is_inference=True,
    )
    return paddle, DownstreamModel(head_config, encoder), encoder, collate
