"""Convert SMILES to the atom-bond and bond-angle inputs expected by GeoGNN."""


def molecule_geometry(value, *, conformers, random_state):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    import numpy as np

    mol = Chem.MolFromSmiles(value)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {value}")
    positions = None
    if mol.GetNumAtoms() <= 400:
        hydrogenated = Chem.AddHs(mol)
        if AllChem.MMFFHasAllMoleculeParams(hydrogenated):
            ids = list(AllChem.EmbedMultipleConfs(
                hydrogenated, numConfs=conformers, randomSeed=random_state
            ))
            if ids:
                energies = AllChem.MMFFOptimizeMoleculeConfs(hydrogenated)
                best = min(range(len(ids)), key=lambda index: energies[index][1])
                mol = Chem.RemoveHs(hydrogenated)
                positions = mol.GetConformer(ids[best]).GetPositions()
    used_2d = positions is None
    if used_2d:
        AllChem.Compute2DCoords(mol)
        positions = mol.GetConformer().GetPositions()
    if not mol.GetNumAtoms() or any(atom.GetAtomicNum() == 0 for atom in mol.GetAtoms()):
        raise ValueError(f"Unsupported atoms in SMILES: {value}")
    return mol, np.asarray(positions, dtype=np.float32), used_2d


def smiles_to_graph(value, *, conformers, random_state):
    from pahelix.utils.compound_tools import mol_to_geognn_graph_data

    mol, positions, used_2d = molecule_geometry(
        value, conformers=conformers, random_state=random_state
    )
    graph = mol_to_geognn_graph_data(mol, positions, dir_type="HT")
    if graph is None:
        raise ValueError(f"Could not build the GeoGNN graph for {value}")
    return graph, used_2d
