from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Sequence

from rdkit import Chem


def default_input_path() -> Path:
    root_path = Path("/root/data/targets.json")
    return root_path if root_path.exists() else Path("targets.json")


def default_output_path() -> Path:
    if Path("/root").exists() and Path("/root/data/targets.json").exists():
        return Path("/root/results/docked_poses.sdf")
    return Path("results/docked_poses.sdf")


def load_targets(path: Path) -> Dict[str, dict]:
    with path.open() as handle:
        return json.load(handle)


def save_sdf(mols: Sequence[Chem.Mol], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = Chem.SDWriter(str(path))
    for mol in mols:
        writer.write(mol)
    writer.close()

