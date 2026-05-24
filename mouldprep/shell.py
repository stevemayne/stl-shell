"""Hollow a solid to a shell, leaving the interface side intact.

Strategy: voxel-erode the solid by the wall thickness and subtract. The
caller is responsible for orienting the mesh so the *back* face points along
-Z; this module then cuts the cavity open on the -Z side. The interface
side (+Z relative to the canonical frame, or any other face) is left
untouched because the erosion preserves wall_thickness of material on every
side, and only -Z is cut open.
"""
from __future__ import annotations
import numpy as np
import trimesh
import manifold3d as m3d
from scipy.ndimage import binary_erosion
from .meshio import to_manifold, from_manifold


def shell_solid(
    solid: trimesh.Trimesh,
    wall_thickness: float,
    open_back: bool = True,
    voxel_pitch: float | None = None,
) -> trimesh.Trimesh:
    """Return a uniform-thickness shell. Expects back face along -Z."""
    if voxel_pitch is None:
        voxel_pitch = max(wall_thickness / 4, solid.extents.min() / 200)

    inner_mesh = _eroded_inner_mesh(solid, wall_thickness, voxel_pitch)
    hollow = to_manifold(solid) - to_manifold(inner_mesh)

    if open_back:
        hollow = _open_back(hollow, solid.bounds)

    return from_manifold(hollow)


def _eroded_inner_mesh(solid: trimesh.Trimesh, wall_thickness: float,
                       voxel_pitch: float | None) -> trimesh.Trimesh:
    if voxel_pitch is None:
        voxel_pitch = max(wall_thickness / 4, solid.extents.min() / 200)
    vox = solid.voxelized(pitch=voxel_pitch).fill()
    erosion = max(int(round(wall_thickness / voxel_pitch)), 1)
    inner_matrix = binary_erosion(vox.matrix, iterations=erosion)
    # Build a fresh VoxelGrid (works) then transform the resulting mesh into
    # world coordinates. trimesh's VoxelGrid.marching_cubes returns vertices
    # in index space; we need to apply vox.transform to get back to world.
    inner_vox = trimesh.voxel.VoxelGrid(
        encoding=trimesh.voxel.encoding.DenseEncoding(inner_matrix),
    )
    mesh = inner_vox.marching_cubes
    mesh.apply_transform(vox.transform)
    return mesh


def _open_back(man: m3d.Manifold, bounds: np.ndarray) -> m3d.Manifold:
    """Cut a slab off the -Z side so the cavity is reachable from behind."""
    lo, hi = bounds
    pad = (hi - lo) * 0.05
    cut_lo = np.array([lo[0] - 1, lo[1] - 1, lo[2] - 1])
    cut_hi = np.array([hi[0] + 1, hi[1] + 1, lo[2] + pad[2]])
    size = cut_hi - cut_lo
    slab = m3d.Manifold.cube(size.tolist(), center=False).translate(cut_lo.tolist())
    return man - slab


def inner_cavity(solid: trimesh.Trimesh, wall_thickness: float,
                 voxel_pitch: float | None = None) -> trimesh.Trimesh:
    """The eroded interior in world coords — used to clip the gyroid infill."""
    return _eroded_inner_mesh(solid, wall_thickness, voxel_pitch)
