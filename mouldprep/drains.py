"""Drill drain holes through the shell.

We accept an explicit list of (point, direction) pairs in world space — the
caller decides drain placement (lowest points of the cavity for a given
pour orientation). A small helper picks the N lowest faces of the cavity
along a given gravity direction.
"""
from __future__ import annotations
from typing import Sequence
import numpy as np
import trimesh
import manifold3d as m3d
from .meshio import to_manifold, from_manifold


def drill_holes(
    mesh: trimesh.Trimesh,
    holes: Sequence[tuple[np.ndarray, np.ndarray]],
    diameter: float = 2.0,
    length: float = 50.0,
) -> trimesh.Trimesh:
    """Subtract cylindrical holes. `holes` is a list of (origin, direction)."""
    if not holes:
        return mesh
    cutters: list[m3d.Manifold] = []
    for origin, direction in holes:
        direction = np.asarray(direction, dtype=float)
        direction /= np.linalg.norm(direction)
        cyl = m3d.Manifold.cylinder(
            height=length, radius_low=diameter / 2, radius_high=diameter / 2,
            circular_segments=24, center=False,
        )
        # cylinder is along +Z by default; rotate to direction, then translate.
        z = np.array([0.0, 0.0, 1.0])
        axis = np.cross(z, direction)
        if np.linalg.norm(axis) < 1e-9:
            # parallel or antiparallel
            if direction[2] < 0:
                cyl = cyl.rotate([180, 0, 0])
        else:
            angle = np.degrees(np.arccos(np.clip(np.dot(z, direction), -1, 1)))
            axis = axis / np.linalg.norm(axis)
            # manifold3d rotates by Euler XYZ; build a rotation via trimesh and bake into vertices
            # Simpler: use Manifold.transform with a 4x4 matrix.
            R = trimesh.transformations.rotation_matrix(np.radians(angle), axis)[:3, :3]
            T = np.eye(4)
            T[:3, :3] = R
            cyl = cyl.transform(T[:3, :].tolist())

        cyl = cyl.translate(list(origin - direction * 1.0))  # start just inside the shell
        cutters.append(cyl)

    cutter = cutters[0]
    for c in cutters[1:]:
        cutter = cutter + c
    drilled = to_manifold(mesh) - cutter
    return from_manifold(drilled)


def auto_drain_points(cavity: trimesh.Trimesh, gravity=(0, 0, -1), n: int = 3):
    """Pick N face centroids most aligned with `gravity` (i.e. lowest pockets)."""
    g = np.asarray(gravity, dtype=float)
    g /= np.linalg.norm(g)
    # Lowest = smallest projection of centroid onto -g
    centroids = cavity.triangles_center
    scores = centroids @ g  # larger = further along gravity = lower
    idx = np.argsort(-scores)[:n]
    return [(centroids[i], -g) for i in idx]  # direction = "up out through the shell"
