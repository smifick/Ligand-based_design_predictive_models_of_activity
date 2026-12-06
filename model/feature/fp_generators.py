from __future__ import annotations

from functools import partial
from numbers import Integral
from typing import Callable

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator

from .atp_geometry import geometry_vector
from .egfr_complex import COMPLEX_FIELDS

FpCallable = Callable[[Chem.Mol], object]
FpFactory = Callable[[dict], FpCallable]

MORGAN_DEFAULTS = {
    "radius": 2,
    "n_bits": 2048,
    "use_features": False,
    "include_chirality": False,
    "use_bond_types": True,
}

_EGFR_MOTIF_SPECS = (
    ("anilinoquinazoline", "c1ccc2ncnc([NX3;H1]c3ccccc3)c2c1"),
    ("anilinoquinoline", "c1ccc2nccc([NX3;H1]c3ccccc3)c2c1"),
    ("aminopyrimidine", "c1nc([NX3;!R])ncc1"),
    ("pyrrolo_2_3_d_pyrimidine", "c1ncnc2[nH,nX3]ccc12"),
    ("chloro_fluoro_anilino", "[NX3;H1]c1cc(Cl)c(F)cc1"),
    ("n_methylindole", "Cn1ccc2ccccc21"),
    ("alpha_beta_unsaturated_amide", "[C;!R]=[C;!R]-[CX3](=[OX1])[NX3]"),
    ("isoindolinone", "O=C1[NX3]Cc2ccccc21"),
    ("thiazolyl_amide", "[CX3](=[OX1])[NX3;H1]c1nccs1"),
    ("para_fluorophenol", "[OX2H]c1ccc(F)cc1"),
    ("aromatic_ch_adjacent_to_ch_and_c", 951226070),
    ("aromatic_ch_between_two_c", 994485099),
    ("acyclic_carbonyl_oxygen", 1510328189),
    ("aromatic_methyl", 422715066),
    ("aromatic_n_adjacent_to_ch_and_c", 1100037548),
    ("ring_ch2_between_two_ring_ch2", 2142032900),
    ("acyclic_ch2_between_two_acyclic_ch2", 1510461303),
    ("contains_zinc_ion", "[Zn+2]"),
)
EGFR_MOTIF_NAMES = tuple(name for name, _ in _EGFR_MOTIF_SPECS)
_EGFR_MOTIF_QUERIES = tuple(
    Chem.MolFromSmarts(query) if isinstance(query, str) else query
    for _, query in _EGFR_MOTIF_SPECS
)
# Keep the appended fragment IDs independent of the configurable Morgan block.
_EGFR_MORGAN = rdFingerprintGenerator.GetMorganGenerator(
    radius=1, includeChirality=False, useBondTypes=True
)

RDKIT_DEFAULTS = {
    "min_path": 1,
    "max_path": 7,
    "n_bits": 2048,
    "use_hs": True,
    "branched_paths": True,
    "use_bond_order": True,
    "num_bits_per_feature": 2,
}

ATOMPAIR_DEFAULTS = {
    "min_distance": 1,
    "max_distance": 30,
    "n_bits": 2048,
    "include_chirality": False,
    "use_2d": True,
}

TORSION_DEFAULTS = {
    "torsion_atom_count": 4,
    "n_bits": 2048,
    "include_chirality": False,
}

MACCS_DEFAULTS: dict = {}

AVALON_DEFAULTS = {
    "n_bits": 512,
    "is_query": False,
    "bit_flags": 15761407,
}

ATP_GEOMETRY_DEFAULTS = {"seed": 42}

MORGAN_ATP_DEFAULTS = {**MORGAN_DEFAULTS, "seed": 42}

EGFR_FINGERPRINT_DEFAULTS = {
    **MORGAN_DEFAULTS,
    "include_3d": False,
    "conformer_seed": 42,
    "num_conformers": 5,
    **{f"include_{block}": False for block in COMPLEX_FIELDS},
    "complex_annotations_path": "",
    "molecule_id_col": "",
}

def _apply(defaults: dict, params: dict) -> dict:
    unknown = set(params) - set(defaults)
    if unknown:
        known = ", ".join(sorted(defaults)) or "нет"
        raise ValueError(
            f"Неизвестные параметры: {', '.join(sorted(unknown))}. Допустимы: {known}"
        )
    resolved = dict(defaults)
    resolved.update(params)
    return resolved


def make_morgan(params: dict) -> FpCallable:
    resolved = _apply(MORGAN_DEFAULTS, params)
    kwargs = {
        "radius": resolved["radius"],
        "fpSize": resolved["n_bits"],
        "includeChirality": resolved["include_chirality"],
        "useBondTypes": resolved["use_bond_types"],
    }
    if resolved["use_features"]:
        kwargs["atomInvariantsGenerator"] = (
            rdFingerprintGenerator.GetMorganFeatureAtomInvGen()
        )
    return rdFingerprintGenerator.GetMorganGenerator(**kwargs).GetFingerprint


def make_morgan_egfr(params: dict) -> FpCallable:
    morgan = make_morgan(params)

    def _fp(mol: Chem.Mol):
        base = morgan(mol)
        offset = base.GetNumBits()
        output = DataStructs.ExplicitBitVect(offset + len(EGFR_MOTIF_NAMES))
        output.SetBitsFromList(list(base.GetOnBits()))

        info = rdFingerprintGenerator.AdditionalOutput()
        info.AllocateBitInfoMap()
        _EGFR_MORGAN.GetSparseCountFingerprint(mol, additionalOutput=info)
        radius_one_ids = {
            bit_id
            for bit_id, atom_environments in info.GetBitInfoMap().items()
            if any(radius == 1 for _, radius in atom_environments)
        }
        for index, query in enumerate(_EGFR_MOTIF_QUERIES, start=offset):
            present = (
                query in radius_one_ids
                if isinstance(query, int)
                else mol.HasSubstructMatch(query)
            )
            if present:
                output.SetBit(index)
        return output

    return _fp


def make_rdkit(params: dict) -> FpCallable:
    resolved = _apply(RDKIT_DEFAULTS, params)
    return rdFingerprintGenerator.GetRDKitFPGenerator(
        minPath=resolved["min_path"],
        maxPath=resolved["max_path"],
        useHs=resolved["use_hs"],
        branchedPaths=resolved["branched_paths"],
        useBondOrder=resolved["use_bond_order"],
        fpSize=resolved["n_bits"],
        numBitsPerFeature=resolved["num_bits_per_feature"],
    ).GetFingerprint


def make_atompair(params: dict) -> FpCallable:
    resolved = _apply(ATOMPAIR_DEFAULTS, params)
    return rdFingerprintGenerator.GetAtomPairGenerator(
        minDistance=resolved["min_distance"],
        maxDistance=resolved["max_distance"],
        includeChirality=resolved["include_chirality"],
        use2D=resolved["use_2d"],
        fpSize=resolved["n_bits"],
    ).GetFingerprint


def make_torsion(params: dict) -> FpCallable:
    resolved = _apply(TORSION_DEFAULTS, params)
    return rdFingerprintGenerator.GetTopologicalTorsionGenerator(
        includeChirality=resolved["include_chirality"],
        torsionAtomCount=resolved["torsion_atom_count"],
        fpSize=resolved["n_bits"],
    ).GetFingerprint


def make_maccs(params: dict) -> FpCallable:
    _apply(MACCS_DEFAULTS, params)
    return MACCSkeys.GenMACCSKeys


def make_avalon(params: dict) -> FpCallable:
    resolved = _apply(AVALON_DEFAULTS, params)
    from rdkit.Avalon import pyAvalonTools

    n_bits = resolved["n_bits"]
    is_query = resolved["is_query"]
    bit_flags = resolved["bit_flags"]

    def _fp(mol: Chem.Mol):
        return pyAvalonTools.GetAvalonFP(
            mol,
            nBits=n_bits,
            isQuery=is_query,
            bitFlags=bit_flags,
        )

    return _fp


def make_atp_geometry(params: dict) -> FpCallable:
    resolved = _apply(ATP_GEOMETRY_DEFAULTS, params)
    seed = resolved["seed"]

    def _fp(mol: Chem.Mol):
        return geometry_vector(mol, seed=seed)

    return _fp


def make_morgan_atp(params: dict) -> FpCallable:
    """Morgan и геометрия ATP-кармана одной строкой признаков."""
    resolved = _apply(MORGAN_ATP_DEFAULTS, params)
    seed = resolved.pop("seed")
    morgan = make_morgan(resolved)

    def _fp(mol: Chem.Mol):
        bitvect = morgan(mol)
        bits = np.zeros((bitvect.GetNumBits(),), dtype=np.float32)
        DataStructs.ConvertToNumpyArray(bitvect, bits)
        return np.concatenate([bits, geometry_vector(mol, seed=seed)])

    return _fp


def make_egfr_fingerprint(params: dict) -> FpCallable:
    from .egfr_fingerprint import ligand_vector

    resolved = _apply(EGFR_FINGERPRINT_DEFAULTS, params)
    if resolved["n_bits"] != 2048:
        raise ValueError("egfr_fingerprint requires a 2048-bit Morgan block.")
    for key in ("include_3d", *(f"include_{block}" for block in COMPLEX_FIELDS)):
        if not isinstance(resolved[key], bool):
            raise ValueError(f"{key} must be a boolean.")
    for key, minimum, maximum in (
        ("conformer_seed", 0, 2**31 - 1),
        ("num_conformers", 1, 2**31 - 1),
    ):
        value = resolved[key]
        if isinstance(value, bool) or not isinstance(value, Integral) or not minimum <= value <= maximum:
            raise ValueError(f"{key} must be an integer between {minimum} and {maximum}.")
    if not isinstance(resolved["molecule_id_col"], str):
        raise ValueError("molecule_id_col must be a string.")

    return partial(
        ligand_vector,
        morgan=make_morgan({key: resolved[key] for key in MORGAN_DEFAULTS}),
        include_3d=resolved["include_3d"],
        conformer_seed=int(resolved["conformer_seed"]),
        num_conformers=int(resolved["num_conformers"]),
    )


# A None factory marks the descriptor that passes the whole input through.
_DESCRIPTOR_SPECS: dict[str, tuple[dict, FpFactory | None]] = {
    "identity": ({}, None),
    "morgan": (MORGAN_DEFAULTS, make_morgan),
    "morgan_egfr": (MORGAN_DEFAULTS, make_morgan_egfr),
    "egfr_fingerprint": (EGFR_FINGERPRINT_DEFAULTS, make_egfr_fingerprint),
    "rdkit": (RDKIT_DEFAULTS, make_rdkit),
    "atompair": (ATOMPAIR_DEFAULTS, make_atompair),
    "torsion": (TORSION_DEFAULTS, make_torsion),
    "maccs": (MACCS_DEFAULTS, make_maccs),
    "avalon": (AVALON_DEFAULTS, make_avalon),
    "atp_geometry": (ATP_GEOMETRY_DEFAULTS, make_atp_geometry),
    "morgan_atp": (MORGAN_ATP_DEFAULTS, make_morgan_atp),
}

FP_GENERATORS: dict[str, FpFactory] = {
    name: factory
    for name, (_, factory) in _DESCRIPTOR_SPECS.items()
    if factory is not None
}

DESCRIPTOR_DEFAULTS = {
    name: defaults for name, (defaults, _) in _DESCRIPTOR_SPECS.items()
}

COMMON_DESCRIPTOR_DEFAULTS = {
    "smiles_col": "std_smiles",
    "n_jobs": 4,
    "on_error": "raise",
    "verbose": 0,
}

DESCRIPTOR_REGISTRY = {
    name: {"name": name, "default": dict(defaults)}
    for name, defaults in DESCRIPTOR_DEFAULTS.items()
}
