"""Build and batch the two graphs expected by upstream RGNN."""
import torch
from rdkit import Chem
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
        if key == "pool_index":
            # The two rows index different node sets.
            return value.new_tensor([[self.num_nodes], [self.num_reduced_nodes]])
        return super().__inc__(key, value, *args, **kwargs)


def smiles_to_graphs(smiles, position, *, use_stereochemistry=False):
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
    reduced = Data(
        x=rg_x_feature(groups),
        edge_index=rg_edges[:, :2].t().contiguous(),
        edge_attr=rg_edges[:, 2:].float(),
    )
    return atoms, reduced


def collate_graphs(graphs):
    atoms, reduced = zip(*graphs)
    return Batch.from_data_list(list(atoms)), Batch.from_data_list(list(reduced))

