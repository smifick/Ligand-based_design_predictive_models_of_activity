"""PyTorch/PyG implementation of the GEM downstream GeoGNN encoder."""
import numpy as np
import torch
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import global_mean_pool
from torch_geometric.utils import scatter
from rdkit.Chem import rdchem

from .graphs import molecule_geometry


ATOM_VOCABS = (
    tuple(range(1, 119)) + (None,), tuple(range(-5, 11)) + (None,),
    tuple(range(11)) + (None,),
    tuple(rdchem.ChiralType.values[i] for i in range(4)),
    tuple(range(9)) + (None,), (False, True),
    tuple(getattr(rdchem.HybridizationType, name) for name in
          ("UNSPECIFIED", "S", "SP", "SP2", "SP3", "SP3D", "SP3D2", "OTHER")),
)
BOND_VOCABS = (tuple(rdchem.BondDir.values.values()), tuple(rdchem.BondType.values.values()), (False, True))


def feature_ids(values, vocabs):
    return [vocab.index(value) + 1 if value in vocab else len(vocab)
            for value, vocab in zip(values, vocabs)]


def smiles_to_graph(value, *, conformers, random_state):
    mol, positions, used_2d = molecule_geometry(
        value, conformers=conformers, random_state=random_state
    )
    atom_ids = [
        feature_ids((a.GetAtomicNum(), a.GetFormalCharge(), a.GetDegree(),
                     a.GetChiralTag(), a.GetTotalNumHs(), a.GetIsAromatic(),
                     a.GetHybridization()), ATOM_VOCABS)
        for a in mol.GetAtoms()
    ]
    edges, bond_ids = [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edges.extend(((i, j), (j, i)))
        ids = feature_ids((bond.GetBondDir(), bond.GetBondType(), bond.IsInRing()), BOND_VOCABS)
        bond_ids.extend((ids, ids))
    for i in range(len(atom_ids)):
        edges.append((i, i))
        bond_ids.append([len(vocab) + 2 for vocab in BOND_VOCABS])

    start, end = np.asarray(edges).T
    directions = positions[end] - positions[start]
    lengths = np.linalg.norm(directions, axis=1)
    incoming = [[] for _ in atom_ids]
    for index, (_, target) in enumerate(edges):
        incoming[target].append(index)
    angle_edges = [(previous, current) for current, (source, _) in enumerate(edges)
                   for previous in incoming[source] if previous != current]
    angle_index = torch.tensor(angle_edges, dtype=torch.long).reshape(-1, 2).T.contiguous()
    a, b = angle_index.numpy()
    norms = [np.linalg.norm(vector) for vector in directions]
    unit = [vector / (norm + 1e-5) for vector, norm in zip(directions, norms)]
    # Keep the original directed-vector convention and dot-product rounding.
    angles = np.asarray([
        np.arccos(np.clip(np.dot(unit[i], unit[j]), -1, 1))
        if lengths[i] and lengths[j] else 0.0
        for i, j in zip(a, b)
    ], dtype=np.float32)
    atoms = Data(x=torch.tensor(atom_ids), edge_index=torch.tensor([start.tolist(), end.tolist()]))
    bonds = Data(x=torch.tensor(bond_ids), edge_index=angle_index,
                 length=torch.from_numpy(lengths), angle=torch.from_numpy(angles))
    return (atoms, bonds), used_2d


class CategoricalEmbedding(nn.Module):
    def __init__(self, vocabs, width):
        super().__init__()
        self.tables = nn.ModuleList(nn.Embedding(len(vocab) + 5, width) for vocab in vocabs)
        for table in self.tables:
            nn.init.xavier_uniform_(table.weight)

    def forward(self, features):
        return sum(table(features[:, i]) for i, table in enumerate(self.tables))


class RBFEmbedding(nn.Module):
    def __init__(self, end, width):
        super().__init__()
        centers = torch.arange(0, end, 0.1)
        self.register_buffer("centers", centers)
        self.linear = nn.Linear(len(centers), width)

    def forward(self, value):
        return self.linear(torch.exp(-10 * (value[:, None] - self.centers).square()))


class GeoBlock(nn.Module):
    def __init__(self, width, dropout, activate):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(width, width * 2), nn.ReLU(), nn.Linear(width * 2, width))
        self.norm = nn.LayerNorm(width)
        self.activation = nn.ReLU() if activate else nn.Identity()
        self.dropout = nn.Dropout(dropout)

    def forward(self, graph, nodes, edge_features):
        source, target = graph.edge_index
        summed = scatter(nodes[source] + edge_features, target, dim=0,
                         dim_size=nodes.size(0), reduce="sum")
        counts = (graph.ptr[1:] - graph.ptr[:-1]).to(nodes.dtype)
        normalized = self.norm(self.mlp(summed)) / counts[graph.batch, None].sqrt()
        return nodes + self.dropout(self.activation(normalized))


class GeoGNN(nn.Module):
    def __init__(self, dropout=0.2, width=32, layers=8):
        super().__init__()
        self.atom_embedding = CategoricalEmbedding(ATOM_VOCABS, width)
        self.bond_embeddings = nn.ModuleList(CategoricalEmbedding(BOND_VOCABS, width) for _ in range(layers + 1))
        self.length_embeddings = nn.ModuleList(RBFEmbedding(2, width) for _ in range(layers + 1))
        self.angle_embeddings = nn.ModuleList(RBFEmbedding(np.pi, width) for _ in range(layers))
        self.atom_blocks = nn.ModuleList(GeoBlock(width, dropout, i < layers - 1) for i in range(layers))
        self.bond_blocks = nn.ModuleList(GeoBlock(width, dropout, i < layers - 1) for i in range(layers))
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 128),
                                  nn.Dropout(dropout), nn.LeakyReLU(0.01), nn.Linear(128, 1))

    def encode(self, atoms, bonds):
        atom_hidden = self.atom_embedding(atoms.x)
        bond_hidden = self.bond_embeddings[0](bonds.x) + self.length_embeddings[0](bonds.length)
        for i, (atom_block, bond_block) in enumerate(zip(self.atom_blocks, self.bond_blocks)):
            atom_hidden = atom_block(atoms, atom_hidden, bond_hidden)
            raw_bonds = self.bond_embeddings[i + 1](bonds.x) + self.length_embeddings[i + 1](bonds.length)
            angles = self.angle_embeddings[i](bonds.angle)
            bond_hidden = bond_block(bonds, raw_bonds, angles)
        return atom_hidden, bond_hidden, global_mean_pool(atom_hidden, atoms.batch)

    def forward(self, atoms, bonds):
        return self.head(self.encode(atoms, bonds)[2])
