from __future__ import annotations

import itertools
import random
from typing import Dict, Iterable, List, Tuple

import numpy as np

from .models import PharmPoint


def seed_matches(
    sites: List[PharmPoint],
    atoms_by_family: Dict[str, List[int]],
    max_sites: int,
    max_combos: int,
) -> Iterable[Tuple[List[PharmPoint], Tuple[int, ...]]]:
    compatible = [(site, atoms_by_family.get(site.family, [])) for site in sites if atoms_by_family.get(site.family)]
    yielded = 0
    for size in range(min(max_sites, len(compatible)), 0, -1):
        for site_subset in itertools.combinations(compatible, size):
            selected_sites = [item[0] for item in site_subset]
            choices = [item[1] for item in site_subset]
            for atom_tuple in itertools.product(*choices):
                yielded += 1
                yield selected_sites, atom_tuple
                if yielded >= max_combos:
                    return


def random_orientations(rng: random.Random, n: int) -> Iterable[np.ndarray]:
    for _ in range(n):
        q = np.array([rng.gauss(0, 1) for _ in range(4)], dtype=float)
        q /= np.linalg.norm(q)
        w, x, y, z = q
        yield np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ],
            dtype=float,
        )


def random_feature_matches(
    sites: List[PharmPoint],
    atoms_by_family: Dict[str, List[int]],
    rng: random.Random,
    n: int,
) -> Iterable[Tuple[List[PharmPoint], Tuple[int, ...]]]:
    compatible = [site for site in sites if atoms_by_family.get(site.family)]
    if not compatible:
        return
    weights = [site.weight for site in compatible]
    for _ in range(n):
        size = rng.randint(3 if len(compatible) >= 3 else 1, min(5, len(compatible)))
        selected: List[PharmPoint] = []
        selected_ids = set()
        for site in rng.choices(compatible, weights=weights, k=size * 3):
            if id(site) not in selected_ids:
                selected.append(site)
                selected_ids.add(id(site))
            if len(selected) == size:
                break
        if len(selected) < size:
            selected = rng.sample(compatible, size)

        used_by_family: Dict[str, set[int]] = {}
        atom_ids: List[int] = []
        for site in selected:
            choices = atoms_by_family[site.family]
            unused = [idx for idx in choices if idx not in used_by_family.setdefault(site.family, set())]
            idx = rng.choice(unused or choices)
            used_by_family[site.family].add(idx)
            atom_ids.append(idx)
        yield selected, tuple(atom_ids)

