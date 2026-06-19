from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

from .models import PharmPoint


def read_sites(raw_sites: Sequence[dict]) -> List[PharmPoint]:
    sites = [
        PharmPoint(
            family=str(site["family"]),
            xyz=np.array([float(site["x"]), float(site["y"]), float(site["z"])], dtype=float),
            weight=float(site["weight"]),
        )
        for site in raw_sites
    ]
    return sorted(sites, key=lambda s: s.weight, reverse=True)


def read_exclusions(raw_excluded: Sequence[dict]) -> List[Tuple[np.ndarray, float]]:
    return [
        (
            np.array([float(sphere["x"]), float(sphere["y"]), float(sphere["z"])], dtype=float),
            float(sphere.get("radius", 1.2)),
        )
        for sphere in raw_excluded
    ]

