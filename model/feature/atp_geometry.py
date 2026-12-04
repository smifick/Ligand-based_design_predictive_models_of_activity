"""Геометрия ATP-конкурентного ингибитора EGFR поверх 2D-отпечатков.

Типичная схема ингибирования: ароматический азот принимает водородную связь
от шарнира (Met793), а остальная молекула занимает объём, в котором иначе
лежал бы ATP. Morgan и SMARTS-мотивы этого не видят: им всё равно, на каком
расстоянии от якоря лежит гидрофобная часть.

Здесь молекула становится геометрическим графом, как в геометрических GNN
и в графовых рекомендательных моделях. Узел — фармакофорная точка
(якорь, донор, центр ароматического кольца, гидрофобный центр), ребро —
расстояние в ангстремах, а не химическая связь. Сообщение вдоль ребра
инвариантно к повороту и сдвигу. Вектор признаков — свёртка этого графа,
её можно склеить с Morgan и отдать бустингу. Сам граф остаётся доступен
для сети, которая заменит ручную свёртку передачей сообщений.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors3D

SEED = 42
POCKET_CUTOFF = 12.0
BIDENTATE_MIN = 2.2
BIDENTATE_MAX = 5.0
HEAVY_SHELLS = ((3.0, 5.0), (5.0, 8.0), (8.0, 12.0), (12.0, 20.0))
AROMATIC_SHELLS = ((0.0, 4.0), (4.0, 7.0), (7.0, 11.0), (11.0, 16.0))

_HINGE = Chem.MolFromSmarts("[n;H0]")
_DONOR = Chem.MolFromSmarts("[N,O;!H0]")
_PARTNER = Chem.MolFromSmarts("[n;H0,$([O;H0]),$([N,O;!H0])]")
_HYDROPHOBE = Chem.MolFromSmarts("[#6;!$(*~[#7,#8,#16])]")

NODE_TYPE_ID = {
    "hinge_acceptor": 0,
    "donor": 1,
    "aromatic": 2,
    "hydrophobe": 3,
}

ATP_GEOMETRY_NAMES = (
    "conformer_ok",
    "has_hinge_anchor",
    "n_hinge_acceptors",
    "n_donors",
    "n_aromatic_rings",
    "n_hydrophobic_atoms",
    "hinge_partner_dist",
    "has_bidentate_hinge",
    "anchor_to_hydrophobe",
    "anchor_to_nearest_aromatic",
    "anchor_to_farthest_heavy",
    "radius_of_gyration",
    "npr1",
    "npr2",
    "asphericity",
    "pocket_heavy_3_5",
    "pocket_heavy_5_8",
    "pocket_heavy_8_12",
    "pocket_heavy_12_20",
    "pocket_aromatic_0_4",
    "pocket_aromatic_4_7",
    "pocket_aromatic_7_11",
    "pocket_aromatic_11_16",
    "n_geom_edges",
)


@dataclass(frozen=True)
class PharmacophoreGraph:
    """Узлы — фармакофорные точки, рёбра — пары ближе POCKET_CUTOFF ангстрем."""

    node_types: tuple[str, ...]
    coordinates: np.ndarray
    edge_index: np.ndarray
    edge_distance: np.ndarray
    anchor: int | None

    @property
    def node_type_ids(self) -> np.ndarray:
        return np.asarray([NODE_TYPE_ID[name] for name in self.node_types], dtype=np.int64)


def geometry_vector(mol: Chem.Mol, seed: int = SEED) -> np.ndarray:
    embedded = _embed(mol, seed)
    if embedded is None:
        return _empty_vector()
    return _vector_from_conformer(embedded)


def pharmacophore_graph(mol: Chem.Mol, seed: int = SEED) -> PharmacophoreGraph:
    embedded = _embed(mol, seed)
    if embedded is None:
        return _empty_graph()
    return _graph_from_conformer(embedded)


def vector_from_conformer(mol: Chem.Mol) -> np.ndarray:
    if mol.GetNumConformers() == 0:
        raise ValueError("У молекулы нет конформера")
    return _vector_from_conformer(mol)


def _empty_vector() -> np.ndarray:
    return np.zeros(len(ATP_GEOMETRY_NAMES), dtype=np.float32)


def _empty_graph() -> PharmacophoreGraph:
    return PharmacophoreGraph((), np.zeros((0, 3), dtype=np.float64),
                              np.zeros((2, 0), dtype=np.int64),
                              np.zeros((0,), dtype=np.float64), None)


def _embed(mol: Chem.Mol, seed: int) -> Chem.Mol | None:
    if mol.GetNumAtoms() == 0:
        return None
    worked = Chem.AddHs(Chem.Mol(mol))
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    params.numThreads = 1
    if AllChem.EmbedMolecule(worked, params) != 0:
        params.useRandomCoords = True
        if AllChem.EmbedMolecule(worked, params) != 0:
            return None
    try:
        AllChem.MMFFOptimizeMolecule(worked, maxIters=200)
    except Exception:
        pass
    try:
        heavy = Chem.RemoveHs(worked)
    except Exception:
        return None
    if heavy.GetNumConformers() == 0 or heavy.GetNumAtoms() == 0:
        return None
    return heavy


def _positions(mol: Chem.Mol) -> np.ndarray:
    return np.asarray(mol.GetConformer().GetPositions(), dtype=np.float64)


def _indices(mol: Chem.Mol, query: Chem.Mol) -> list[int]:
    found = set()
    for match in mol.GetSubstructMatches(query):
        found.update(match)
    return sorted(found)


def _aromatic_centroids(mol: Chem.Mol, positions: np.ndarray) -> np.ndarray:
    centroids = []
    for ring in mol.GetRingInfo().AtomRings():
        if all(mol.GetAtomWithIdx(index).GetIsAromatic() for index in ring):
            centroids.append(positions[list(ring)].mean(axis=0))
    if not centroids:
        return np.zeros((0, 3), dtype=np.float64)
    return np.vstack(centroids)


def _graph_from_conformer(mol: Chem.Mol) -> PharmacophoreGraph:
    positions = _positions(mol)
    hinge = _indices(mol, _HINGE)
    donors = [index for index in _indices(mol, _DONOR) if index not in hinge]
    hydrophobes = _indices(mol, _HYDROPHOBE)
    centroids = _aromatic_centroids(mol, positions)

    nodes: list[tuple[str, np.ndarray]] = [("hinge_acceptor", positions[index]) for index in hinge]
    nodes.extend(("donor", positions[index]) for index in donors)
    nodes.extend(("aromatic", centroid) for centroid in centroids)
    if len(hydrophobes):
        nodes.append(("hydrophobe", positions[hydrophobes].mean(axis=0)))

    if not nodes:
        return _empty_graph()

    coordinates = np.vstack([xyz for _, xyz in nodes])
    anchor = _anchor_index(coordinates, [name for name, _ in nodes])
    if len(nodes) < 2:
        return PharmacophoreGraph(
            tuple(name for name, _ in nodes), coordinates,
            np.zeros((2, 0), dtype=np.int64), np.zeros((0,), dtype=np.float64), anchor,
        )

    distance = np.linalg.norm(coordinates[:, None, :] - coordinates[None, :, :], axis=2)
    left, right = np.triu_indices(len(nodes), k=1)
    keep = distance[left, right] <= POCKET_CUTOFF
    return PharmacophoreGraph(
        tuple(name for name, _ in nodes),
        coordinates,
        np.vstack([left[keep], right[keep]]).astype(np.int64),
        distance[left, right][keep].astype(np.float64),
        anchor,
    )


def _anchor_index(coordinates: np.ndarray, types: list[str]) -> int | None:
    hinge_ids = [index for index, name in enumerate(types) if name == "hinge_acceptor"]
    if not hinge_ids:
        return None
    hydrophobe_ids = [index for index, name in enumerate(types) if name == "hydrophobe"]
    if not hydrophobe_ids:
        return hinge_ids[0]
    target = coordinates[hydrophobe_ids[0]]
    return max(hinge_ids, key=lambda index: np.linalg.norm(coordinates[index] - target))


def _vector_from_conformer(mol: Chem.Mol) -> np.ndarray:
    positions = _positions(mol)
    graph = _graph_from_conformer(mol)
    hinge = _indices(mol, _HINGE)
    donors = _indices(mol, _DONOR)
    hydrophobes = _indices(mol, _HYDROPHOBE)
    centroids = _aromatic_centroids(mol, positions)
    heavy = [atom.GetIdx() for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1]
    values = _empty_vector()
    names = ATP_GEOMETRY_NAMES
    put = dict(zip(names, range(len(names))))

    def set_value(name: str, value: float) -> None:
        values[put[name]] = np.float32(value)

    set_value("conformer_ok", 1.0)
    set_value("n_hinge_acceptors", len(hinge))
    set_value("n_donors", len(donors))
    set_value("n_aromatic_rings", len(centroids))
    set_value("n_hydrophobic_atoms", len(hydrophobes))
    set_value("n_geom_edges", graph.edge_distance.size)
    _set_shape(mol, set_value)

    if graph.anchor is None:
        return values

    anchor_xyz = graph.coordinates[graph.anchor]
    set_value("has_hinge_anchor", 1.0)
    set_value("hinge_partner_dist", _partner_distance(mol, positions, anchor_xyz))
    set_value(
        "has_bidentate_hinge",
        float(BIDENTATE_MIN <= values[put["hinge_partner_dist"]] <= BIDENTATE_MAX),
    )
    if len(hydrophobes):
        hydrophobe_xyz = positions[hydrophobes].mean(axis=0)
        set_value("anchor_to_hydrophobe", np.linalg.norm(anchor_xyz - hydrophobe_xyz))
    if len(centroids):
        ring_distance = np.linalg.norm(centroids - anchor_xyz, axis=1)
        # Центр собственного кольца якоря лежит в ~1.4 Å и не описывает карман.
        other_rings = ring_distance[ring_distance > 2.5]
        if other_rings.size:
            set_value("anchor_to_nearest_aromatic", float(other_rings.min()))
        for (low, high), name in zip(AROMATIC_SHELLS, (
            "pocket_aromatic_0_4", "pocket_aromatic_4_7",
            "pocket_aromatic_7_11", "pocket_aromatic_11_16",
        )):
            set_value(name, float(np.sum((ring_distance > low) & (ring_distance <= high))))
    others = [index for index in heavy if np.linalg.norm(positions[index] - anchor_xyz) > 1e-8]
    if others:
        heavy_distance = np.linalg.norm(positions[others] - anchor_xyz, axis=1)
        set_value("anchor_to_farthest_heavy", float(heavy_distance.max()))
        for (low, high), name in zip(HEAVY_SHELLS, (
            "pocket_heavy_3_5", "pocket_heavy_5_8", "pocket_heavy_8_12", "pocket_heavy_12_20",
        )):
            set_value(name, float(np.mean((heavy_distance > low) & (heavy_distance <= high))))
    return values


def _partner_distance(mol, positions, anchor_xyz) -> float:
    partners = _indices(mol, _PARTNER)
    if not partners:
        return 0.0
    distance = np.linalg.norm(positions[partners] - anchor_xyz, axis=1)
    # Сам якорь лежит на нуле; ближайший другой атом и есть второй контакт шарнира.
    others = distance[distance > 0.5]
    if others.size == 0:
        return 0.0
    return float(others.min())


def _set_shape(mol: Chem.Mol, set_value) -> None:
    try:
        set_value("radius_of_gyration", Descriptors3D.RadiusOfGyration(mol))
        set_value("npr1", Descriptors3D.NPR1(mol))
        set_value("npr2", Descriptors3D.NPR2(mol))
        set_value("asphericity", Descriptors3D.Asphericity(mol))
    except Exception:
        return
