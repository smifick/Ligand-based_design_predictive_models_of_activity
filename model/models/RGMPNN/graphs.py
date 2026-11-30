"""Build and batch the two graphs expected by upstream RGNN."""
import warnings

import torch
from rdkit import Chem
from rdkit.Chem import AllChem
from torch_geometric.data import Batch, Data

from .upstream.atom_feature import atom_feature
from .upstream.bond_feature import bond_feature
from .upstream.reduced_features import rg_feature, rg_x_feature


_CIP_CATEGORIES = {"R": 1, "S": 2, "r": 3, "s": 4}
_BOND_STEREO_CATEGORIES = {
    Chem.BondStereo.STEREONONE: 0,
    Chem.BondStereo.STEREOE: 1,
    Chem.BondStereo.STEREOTRANS: 1,
    Chem.BondStereo.STEREOZ: 2,
    Chem.BondStereo.STEREOCIS: 2,
    Chem.BondStereo.STEREOANY: 3,
}


def add_stereo_features(mol, x, edge_index, edge_attr):
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True, flagPossibleStereoCenters=True)
    atom_categories = []
    for atom in mol.GetAtoms():
        if atom.HasProp("_CIPCode"):
            category = _CIP_CATEGORIES.get(atom.GetProp("_CIPCode"), 6)
        elif atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED:
            category = 6
        else:
            category = 5 if atom.HasProp("_ChiralityPossible") else 0
        atom_categories.append(category)

    bond_categories = [
        _BOND_STEREO_CATEGORIES.get(mol.GetBondBetweenAtoms(start, end).GetStereo(), 4)
        for start, end in edge_index.t().tolist()
    ]
    atom_stereo = torch.nn.functional.one_hot(torch.tensor(atom_categories), num_classes=7)
    bond_stereo = torch.nn.functional.one_hot(
        torch.tensor(bond_categories, dtype=torch.long), num_classes=5
    )
    return torch.cat((x, atom_stereo.to(x.dtype)), dim=1), torch.cat(
        (edge_attr, bond_stereo.to(edge_attr.dtype)), dim=1
    )


class AtomGraph(Data):
    def __inc__(self, key, value, *args, **kwargs):
        if key == "angle_index":
            return self.edge_index.size(1)
        if key == "pool_index":
            # The two rows index different node sets.
            return value.new_tensor([[self.num_nodes], [self.num_reduced_nodes]])
        return super().__inc__(key, value, *args, **kwargs)


def graph_geometry(mol, edge_index, edge_attr):
    """Add bond distances and connect consecutive directed bonds by their angle."""
    conformer_mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 67
    params.useSmallRingTorsions = True
    status = AllChem.EmbedMolecule(conformer_mol, params)
    distances = edge_attr.new_zeros((edge_attr.size(0), 2))
    empty_index = edge_index.new_empty((2, 0))
    empty_angles = edge_attr.new_empty((0, 1))
    if status < 0:
        warnings.warn("ETKDG could not embed a molecule; its geometry is masked.", stacklevel=2)
        return torch.cat((edge_attr, distances), dim=1), empty_index, empty_angles

    coordinates = torch.as_tensor(
        conformer_mol.GetConformer().GetPositions(), dtype=edge_attr.dtype
    )
    start, end = edge_index
    vectors = coordinates[end] - coordinates[start]
    lengths = torch.linalg.vector_norm(vectors, dim=1)
    distances[:, 0] = lengths
    distances[:, 1] = 1
    incoming = [[] for _ in mol.GetAtoms()]
    edges = edge_index.t().tolist()
    for index, (_, target) in enumerate(edges):
        incoming[target].append(index)
    pairs = [
        (previous, current)
        for current, (center, target) in enumerate(edges)
        for previous in incoming[center]
        if edges[previous][0] != target
    ]
    if not pairs:
        return torch.cat((edge_attr, distances), dim=1), empty_index, empty_angles
    angle_index = torch.tensor(pairs, dtype=torch.long).t().contiguous()
    previous, current = angle_index
    cosines = torch.nn.functional.cosine_similarity(-vectors[previous], vectors[current])
    return torch.cat((edge_attr, distances), dim=1), angle_index, cosines[:, None]


def smiles_to_graphs(smiles, position, *, use_geometry=False, use_stereochemistry=False):
    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError(f"Missing SMILES at row {position}")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError(f"Invalid SMILES at row {position}: {smiles!r}")

    x = atom_feature(mol, atom_types=118)
    edge_index, edge_attr = bond_feature(mol, bond_type_num=4)
    if use_stereochemistry:
        x, edge_attr = add_stereo_features(mol, x, edge_index, edge_attr)
    groups, membership, rg_edges = rg_feature(mol, edge_index)
    atoms = AtomGraph(
        x=x, edge_index=edge_index, edge_attr=edge_attr,
        pool_index=membership[:, [1, 0]].t().contiguous(),
        num_reduced_nodes=len(groups),
    )
    if use_geometry:
        atoms.edge_attr, atoms.angle_index, atoms.angle_attr = graph_geometry(
            mol, edge_index, edge_attr
        )
    reduced = Data(
        x=rg_x_feature(groups),
        edge_index=rg_edges[:, :2].t().contiguous(),
        edge_attr=rg_edges[:, 2:].float(),
    )
    return atoms, reduced


def collate_graphs(graphs):
    atoms, reduced = zip(*graphs)
    return Batch.from_data_list(list(atoms)), Batch.from_data_list(list(reduced))

