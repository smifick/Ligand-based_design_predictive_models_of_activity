
from __future__ import annotations

import logging
from functools import partial
from typing import Optional, Sequence

import numpy as np
from joblib import Parallel, delayed
from rdkit import Chem, RDLogger
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from .atp_geometry import ATP_GEOMETRY_NAMES
from .egfr_complex import COMPLEX_FIELDS, load_annotations
from .fp_generators import (
    EGFR_MOTIF_NAMES,
    FP_GENERATORS,
    FpCallable,
)

RDLogger.DisableLog("rdApp.*")

logger = logging.getLogger(__name__)

def _resolve_fp_callable(fp_type: str, fp_params: dict) -> FpCallable:
    try:
        factory = FP_GENERATORS[fp_type]
    except KeyError as exc:
        known = ", ".join(sorted(FP_GENERATORS))
        raise ValueError(
            f"Unknown fp_type: {fp_type!r}. Known: {known}"
        ) from exc
    return factory(fp_params)


def _smiles_to_fp(
    smiles: str,
    fp_type: str,
    fp_params: dict,
    *,
    fp_callable: FpCallable | None = None,
) -> Optional[np.ndarray]:
    if not isinstance(smiles, str) or not smiles:
        return None

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    generate = fp_callable or _resolve_fp_callable(fp_type, fp_params)
    fp = generate(mol)
    if isinstance(fp, np.ndarray):
        return np.asarray(fp, dtype=np.float32)

    arr = np.zeros((fp.GetNumBits(),), dtype=np.uint8)
    Chem.DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


class SmilesToFingerprint(BaseEstimator, TransformerMixin):

    def __init__(
        self,
        smiles_col: str = "std_smiles",
        fp_type: str = "morgan",
        n_jobs: int = -1,
        on_error: str = "zero",
        verbose: int = 0,
        fp_params: Optional[dict] = None,
    ):
        self.smiles_col = smiles_col
        self.fp_type = fp_type
        self.n_jobs = n_jobs
        self.on_error = on_error
        self.verbose = verbose
        self.fp_params = fp_params

    def _extract_smiles(self, X) -> Sequence[str]:
        # pandas DataFrame
        if hasattr(X, "columns") and self.smiles_col in getattr(X, "columns", []):
            return X[self.smiles_col].tolist()
        # pandas Series / ndarray / list
        if hasattr(X, "tolist"):
            return X.tolist()
        return list(X)

    def _fp_params(self) -> dict:
        return {} if self.fp_params is None else dict(self.fp_params)

    def fit(self, X, y=None):
        if self.fp_type == "identity":
            self.input_features_ = getattr(X, "columns", None)
            return self

        if self.fp_type == "egfr_fingerprint":
            from .egfr_fingerprint import feature_names

            params = self._fp_params()
            _resolve_fp_callable(self.fp_type, params)
            self.egfr_blocks_ = tuple(
                block for block in COMPLEX_FIELDS if params.get(f"include_{block}", False)
            )
            self.egfr_names_ = feature_names(params.get("include_3d", False), self.egfr_blocks_)
            self.egfr_annotations_ = load_annotations(
                params.get("complex_annotations_path"), self.egfr_blocks_,
            )
            self.n_features_ = len(self.egfr_names_)
            self.dtype_ = np.dtype(np.float32)
            self.n_invalid_ = 0
            return self

        probe = _smiles_to_fp("C", self.fp_type, self._fp_params())
        if probe is None:
            raise RuntimeError("Не удалось сгенерировать пробный фингерпринт.")
        self.n_features_ = probe.shape[0]
        self.dtype_ = probe.dtype
        self.n_invalid_ = 0
        return self

    def transform(self, X):
        if self.fp_type == "identity":
            return X

        check_is_fitted(self, ["n_features_"])

        smiles_list = self._extract_smiles(X)
        n_features = self.n_features_
        dtype = getattr(self, "dtype_", np.uint8)
        fp_params = self._fp_params()

        if self.verbose:
            logger.info("Генерация %s FP для %d молекул...", self.fp_type, len(smiles_list))

        if self.fp_type == "egfr_fingerprint":
            jobs = self._egfr_jobs(X, smiles_list, fp_params)
        else:
            jobs = (delayed(_smiles_to_fp)(s, self.fp_type, fp_params) for s in smiles_list)
        results = Parallel(n_jobs=self.n_jobs, backend="threading")(jobs)

        n_invalid = sum(r is None for r in results)
        self.n_invalid_ = n_invalid
        if n_invalid and self.verbose:
            logger.warning("Невалидных SMILES: %d / %d", n_invalid, len(results))

        if n_invalid and self.on_error == "raise":
            raise ValueError(f"{n_invalid} SMILES не удалось распарсить.")
        out = np.zeros((len(results), n_features), dtype=dtype)
        for i, r in enumerate(results):
            if r is None:
                if self.on_error == "drop":
                    out[i, :] = np.nan  # помечаем строку как «удалить»
                # 'zero' и 'drop' для невалидных оставляют нули/nan
                continue
            out[i, :] = r.astype(dtype, copy=False)

        return out

    def _egfr_jobs(self, X, smiles_list, params):
        ligand = _resolve_fp_callable(self.fp_type, params)
        if not self.egfr_blocks_:
            return (
                delayed(_smiles_to_fp)(smiles, self.fp_type, params, fp_callable=ligand)
                for smiles in smiles_list
            )
        id_col = params.get("molecule_id_col")
        ids = [None] * len(smiles_list)
        if id_col and id_col in getattr(X, "columns", ()):
            ids = X[id_col].tolist()
        missing = np.full(sum(len(COMPLEX_FIELDS[block]) for block in self.egfr_blocks_), np.nan)

        def with_complex(mol, molecule_id):
            if not id_col:
                molecule_id = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
            annotation = self.egfr_annotations_.get(molecule_id) if isinstance(molecule_id, str) else None
            ligand_features = ligand(mol)
            complex_features = missing if annotation is None else np.concatenate(annotation)
            return np.concatenate((ligand_features, complex_features), dtype=np.float32)

        return (
            delayed(_smiles_to_fp)(
                smiles, self.fp_type, params, fp_callable=partial(with_complex, molecule_id=molecule_id),
            )
            for smiles, molecule_id in zip(smiles_list, ids)
        )

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        if self.fp_type == "identity":
            check_is_fitted(self, ["input_features_"])
            names = self.input_features_ if input_features is None else input_features
            if names is None:
                raise ValueError("Pass input_features for identity input without column names.")
            return np.asarray(names, dtype=object)

        check_is_fitted(self, ["n_features_"])
        if self.fp_type == "egfr_fingerprint":
            return np.asarray(self.egfr_names_, dtype=object)
        if self.fp_type == "morgan_egfr":
            morgan_size = self.n_features_ - len(EGFR_MOTIF_NAMES)
            morgan_names = [f"morgan_{i}" for i in range(morgan_size)]
            motif_names = [f"egfr_{name}" for name in EGFR_MOTIF_NAMES]
            return np.asarray(morgan_names + motif_names, dtype=object)
        if self.fp_type == "atp_geometry":
            return np.asarray(ATP_GEOMETRY_NAMES, dtype=object)
        if self.fp_type == "morgan_atp":
            morgan_size = self.n_features_ - len(ATP_GEOMETRY_NAMES)
            morgan_names = [f"morgan_{i}" for i in range(morgan_size)]
            return np.asarray([*morgan_names, *ATP_GEOMETRY_NAMES], dtype=object)
        return np.array([f"{self.fp_type}_{i}" for i in range(self.n_features_)], dtype=object)
