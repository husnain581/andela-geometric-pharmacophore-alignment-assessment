from __future__ import annotations

from dataclasses import dataclass

import numpy as np


SITE_MATCH_WIDTH = 1.25
EXCLUSION_SLACK = 0.10
FEATURE_FAMILIES = ("Donor", "Acceptor", "Hydrophobe", "Aromatic")


@dataclass(frozen=True)
class PharmPoint:
    family: str
    xyz: np.ndarray
    weight: float


@dataclass
class DockedPose:
    score: float
    atom_positions: np.ndarray
    conformer_id: int
    matched_points: int

