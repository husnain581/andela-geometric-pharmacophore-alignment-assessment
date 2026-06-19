from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .models import EXCLUSION_SLACK, SITE_MATCH_WIDTH, PharmPoint


def fit_points(src: np.ndarray, dst: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    src_centroid = src.mean(axis=0)
    dst_centroid = dst.mean(axis=0)
    src_centered = src - src_centroid
    dst_centered = dst - dst_centroid
    cov = src_centered.T @ dst_centered
    u, _s, vt = np.linalg.svd(cov)
    correction = np.eye(3)
    correction[2, 2] = np.linalg.det(vt.T @ u.T)
    rotation = vt.T @ correction @ u.T
    translation = dst_centroid - src_centroid @ rotation.T
    return rotation, translation


def weighted_fit_points(src: np.ndarray, dst: np.ndarray, weights: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    weights = weights / np.sum(weights)
    src_centroid = np.sum(src * weights[:, None], axis=0)
    dst_centroid = np.sum(dst * weights[:, None], axis=0)
    src_centered = src - src_centroid
    dst_centered = dst - dst_centroid
    cov = (src_centered * weights[:, None]).T @ dst_centered
    u, _s, vt = np.linalg.svd(cov)
    correction = np.eye(3)
    correction[2, 2] = np.linalg.det(vt.T @ u.T)
    rotation = vt.T @ correction @ u.T
    translation = dst_centroid - src_centroid @ rotation.T
    return rotation, translation


def move_coords(coords: np.ndarray, rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    return coords @ rotation.T + translation


def pharmacophore_score(coords: np.ndarray, sites: Sequence[PharmPoint], atoms_by_family: Dict[str, List[int]]) -> float:
    score = 0.0
    for site in sites:
        atom_ids = atoms_by_family.get(site.family, [])
        if not atom_ids:
            continue
        distances = np.linalg.norm(coords[atom_ids] - site.xyz, axis=1)
        d = float(np.min(distances))
        score += site.weight * math.exp(-((d / SITE_MATCH_WIDTH) ** 2))
    return score


def hits_exclusion(coords: np.ndarray, excluded: Sequence[Tuple[np.ndarray, float]]) -> bool:
    for center, radius in excluded:
        if np.any(np.linalg.norm(coords - center, axis=1) < (radius - EXCLUSION_SLACK)):
            return True
    return False


def polish_fit(
    coords: np.ndarray,
    sites: Sequence[PharmPoint],
    atoms_by_family: Dict[str, List[int]],
    rotation: np.ndarray,
    translation: np.ndarray,
    rounds: int = 4,
) -> Tuple[np.ndarray, np.ndarray]:
    for _ in range(rounds):
        pose_coords = move_coords(coords, rotation, translation)
        src_rows = []
        dst_rows = []
        weights = []
        for site in sites:
            atom_ids = atoms_by_family.get(site.family, [])
            if not atom_ids:
                continue
            nearest = min(atom_ids, key=lambda idx: float(np.linalg.norm(pose_coords[idx] - site.xyz)))
            src_rows.append(coords[nearest])
            dst_rows.append(site.xyz)
            weights.append(site.weight)
        if len(src_rows) < 2:
            break
        rotation, translation = weighted_fit_points(
            np.array(src_rows, dtype=float),
            np.array(dst_rows, dtype=float),
            np.array(weights, dtype=float),
        )
    return rotation, translation

