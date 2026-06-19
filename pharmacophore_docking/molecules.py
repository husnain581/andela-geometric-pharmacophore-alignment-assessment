from __future__ import annotations

import os
from typing import Dict, List

import numpy as np
from rdkit import Chem, RDConfig
from rdkit.Chem import AllChem, ChemicalFeatures

from .models import FEATURE_FAMILIES


def mol_from_smiles(smiles: str) -> Chem.Mol:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Cannot parse SMILES: {smiles}")
    return mol


def make_conformers(mol: Chem.Mol, max_confs: int, seed: int) -> Chem.Mol:
    mol_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.useRandomCoords = True
    params.pruneRmsThresh = 0.20
    params.numThreads = 0
    ids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=max_confs, params=params))
    if not ids:
        raise RuntimeError("RDKit failed to generate conformers")

    props = AllChem.MMFFGetMoleculeProperties(mol_h, mmffVariant="MMFF94s")
    if props is not None:
        AllChem.MMFFOptimizeMoleculeConfs(mol_h, numThreads=0, maxIters=300)
    else:
        AllChem.UFFOptimizeMoleculeConfs(mol_h, numThreads=0, maxIters=300)
    return Chem.RemoveHs(mol_h)


def pick_feature_atoms(mol: Chem.Mol) -> Dict[str, List[int]]:
    fdef = os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef")
    factory = ChemicalFeatures.BuildFeatureFactory(fdef)
    atoms = {family: set() for family in FEATURE_FAMILIES}

    for feat in factory.GetFeaturesForMol(mol):
        family = feat.GetFamily()
        if family in atoms:
            atoms[family].update(int(i) for i in feat.GetAtomIds())

    # RDKit features are feature-centric. The scorer is atom-centric, so add a
    # small set of direct atom rules to avoid missing obvious matches.
    for atom in mol.GetAtoms():
        idx = atom.GetIdx()
        atomic_num = atom.GetAtomicNum()
        if atom.GetIsAromatic():
            atoms["Aromatic"].add(idx)
        if atomic_num in (6, 9, 17, 35, 53) and not atom.GetIsAromatic():
            atoms["Hydrophobe"].add(idx)
        if atomic_num in (7, 8, 16) and atom.GetTotalNumHs() > 0:
            atoms["Donor"].add(idx)
        if atomic_num in (7, 8, 16):
            atoms["Acceptor"].add(idx)

    return {family: sorted(indices) for family, indices in atoms.items()}


def get_atom_positions(mol: Chem.Mol, conf_id: int) -> np.ndarray:
    conf = mol.GetConformer(conf_id)
    return np.array(
        [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(mol.GetNumAtoms())],
        dtype=float,
    )


def set_atom_positions(mol: Chem.Mol, coords: np.ndarray, conf_id: int = 0) -> None:
    conf = mol.GetConformer(conf_id)
    for idx, (x, y, z) in enumerate(coords):
        conf.SetAtomPosition(idx, (float(x), float(y), float(z)))

