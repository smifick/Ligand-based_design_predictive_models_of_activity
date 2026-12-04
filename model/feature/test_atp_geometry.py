import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

_FEATURE = Path(__file__).resolve().parent
_SPEC = importlib.util.spec_from_file_location("atp_geometry", _FEATURE / "atp_geometry.py")
_GEOMETRY = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _GEOMETRY
_SPEC.loader.exec_module(_GEOMETRY)

ATP_GEOMETRY_NAMES = _GEOMETRY.ATP_GEOMETRY_NAMES
geometry_vector = _GEOMETRY.geometry_vector
pharmacophore_graph = _GEOMETRY.pharmacophore_graph
vector_from_conformer = _GEOMETRY.vector_from_conformer


GEFITINIB = "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1"
PYRIDINE = "c1ccncc1"
HEXANE = "CCCCCC"


def _named(vector):
    return dict(zip(ATP_GEOMETRY_NAMES, vector.tolist()))


class AtpGeometryTests(unittest.TestCase):
    def test_gefitinib_has_hinge_and_reaches_farther_than_pyridine(self):
        gef = _named(geometry_vector(Chem.MolFromSmiles(GEFITINIB)))
        pyridine = _named(geometry_vector(Chem.MolFromSmiles(PYRIDINE)))
        hexane = _named(geometry_vector(Chem.MolFromSmiles(HEXANE)))

        self.assertEqual(gef["conformer_ok"], 1.0)
        self.assertEqual(gef["has_hinge_anchor"], 1.0)
        self.assertEqual(pyridine["has_hinge_anchor"], 1.0)
        self.assertEqual(hexane["has_hinge_anchor"], 0.0)
        self.assertGreater(gef["n_hinge_acceptors"], 1)
        self.assertEqual(gef["has_bidentate_hinge"], 1.0)
        self.assertGreater(gef["anchor_to_farthest_heavy"], pyridine["anchor_to_farthest_heavy"] + 4)
        self.assertGreater(gef["anchor_to_hydrophobe"], 3)
        self.assertGreater(gef["anchor_to_nearest_aromatic"], 2.5)
        self.assertGreater(gef["pocket_heavy_5_8"] + gef["pocket_heavy_8_12"], 0.2)

    def test_distances_do_not_change_when_the_conformer_is_rotated(self):
        mol = Chem.AddHs(Chem.MolFromSmiles(GEFITINIB))
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        params.numThreads = 1
        self.assertEqual(AllChem.EmbedMolecule(mol, params), 0)
        heavy = Chem.RemoveHs(mol)
        original = vector_from_conformer(heavy)

        rotation = np.array([
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ])
        shifted = Chem.Mol(heavy)
        conformer = shifted.GetConformer()
        for index, xyz in enumerate(np.asarray(conformer.GetPositions()) @ rotation.T + 25.0):
            conformer.SetAtomPosition(int(index), xyz.tolist())

        rotated = vector_from_conformer(shifted)
        np.testing.assert_allclose(original, rotated, atol=1e-5)

    def test_pharmacophore_edges_are_spatial_and_within_the_pocket_cutoff(self):
        graph = pharmacophore_graph(Chem.MolFromSmiles(GEFITINIB))
        self.assertIsNotNone(graph.anchor)
        self.assertEqual(graph.node_types[graph.anchor], "hinge_acceptor")
        self.assertGreater(graph.edge_distance.size, 0)
        self.assertTrue(np.all(graph.edge_distance <= 12.0))
        left, right = graph.edge_index
        rebuilt = np.linalg.norm(graph.coordinates[left] - graph.coordinates[right], axis=1)
        np.testing.assert_allclose(rebuilt, graph.edge_distance, atol=1e-8)

    def test_morgan_atp_appends_named_geometry_after_the_fingerprint(self):
        import types
        added = [name for name in ("model", "model.feature", "model.feature.atp_geometry")
                 if name not in sys.modules]
        package = types.ModuleType("model")
        feature = types.ModuleType("model.feature")
        feature.atp_geometry = _GEOMETRY
        sys.modules.setdefault("model", package)
        sys.modules.setdefault("model.feature", feature)
        sys.modules.setdefault("model.feature.atp_geometry", _GEOMETRY)
        spec = importlib.util.spec_from_file_location(
            "model.feature.fp_generators", _FEATURE / "fp_generators.py")
        generators = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = generators
        try:
            spec.loader.exec_module(generators)
            self.assertIn("atp_geometry", generators.DESCRIPTOR_REGISTRY)
            self.assertIn("morgan_atp", generators.DESCRIPTOR_REGISTRY)
            vector = generators.make_morgan_atp({})(Chem.MolFromSmiles(GEFITINIB))
            self.assertEqual(vector.shape, (2048 + len(ATP_GEOMETRY_NAMES),))
            self.assertEqual(float(vector[2048 + ATP_GEOMETRY_NAMES.index("has_hinge_anchor")]), 1.0)
        finally:
            sys.modules.pop(spec.name, None)
            for name in added:
                sys.modules.pop(name, None)

    def test_transformer_keeps_geometry_names(self):
        sys.path.insert(0, str(_FEATURE.parents[1]))
        try:
            from model.feature.fp_transformer import SmilesToFingerprint
        except ModuleNotFoundError as exc:
            self.skipTest(f"Трансформер пропущен, нет зависимости: {exc.name}")

        transformer = SmilesToFingerprint(fp_type="morgan_atp", n_jobs=1)
        matrix = transformer.fit_transform([GEFITINIB, "not_a_smiles", PYRIDINE])
        self.assertEqual(matrix.dtype, np.float32)
        self.assertEqual(matrix.shape[1], 2048 + len(ATP_GEOMETRY_NAMES))
        names = transformer.get_feature_names_out()
        self.assertEqual(names[0], "morgan_0")
        self.assertEqual(names[-1], ATP_GEOMETRY_NAMES[-1])
        self.assertEqual(matrix[1].sum(), 0.0)
        self.assertEqual(matrix[0, names.tolist().index("has_hinge_anchor")], 1.0)


if __name__ == "__main__":
    unittest.main()
