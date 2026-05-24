"""Arched, self-supporting infill that fills the hollow cavity.

We use a gyroid TPMS — sin(x)cos(y)+sin(y)cos(z)+sin(z)cos(x) = iso — because:
  * it's smooth and arch-like (good support for the cavity ceiling),
  * it self-supports for FDM printing (no overhangs > ~45°),
  * it has continuous open channels in every direction (resin drains freely).

Pipeline:
  1. compute inner cavity = original_solid eroded by wall_thickness (we
     already do this in shell.py; we recompute or pass it in).
  2. evaluate gyroid SDF on a voxel grid spanning the cavity bbox.
  3. marching_cubes to get the gyroid surface mesh, thicken to a solid by
     taking |gyroid| < t (a thick iso-band gives a solid network).
  4. intersect with the cavity volume so it only exists inside.
  5. union with the shell.

This file currently sketches the gyroid generation. The intersect-with-cavity
step needs a Manifold of the cavity volume — easiest to pass it in from the
shell stage rather than recompute.
"""
from __future__ import annotations
import numpy as np
import trimesh
import manifold3d as m3d
from skimage import measure
from .meshio import to_manifold, from_manifold


def gyroid_infill(
    clip_volume: trimesh.Trimesh,
    period: float = 15.0,
    wall_t: float = 1.2,
    resolution: float = 1.0,
) -> trimesh.Trimesh:
    """Build a gyroid solid clipped to `clip_volume`.

    Pass the ORIGINAL solid (smooth STL) — not a voxel-derived eroded cavity —
    so the clip boundary is smooth. Gyroid material outside the cavity but
    inside the solid will be absorbed by the subsequent union with the shell.

    period:  gyroid cell size (mm). Larger = bigger arches, more drain space.
    wall_t:  gyroid sheet thickness (mm).
    resolution: voxel pitch for the SDF sampling (mm). Smaller = smoother, slower.
    """
    lo, hi = clip_volume.bounds
    pad = period
    lo = lo - pad
    hi = hi + pad

    nx, ny, nz = np.maximum(np.ceil((hi - lo) / resolution).astype(int), 4)
    xs = np.linspace(lo[0], hi[0], nx)
    ys = np.linspace(lo[1], hi[1], ny)
    zs = np.linspace(lo[2], hi[2], nz)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")

    k = 2 * np.pi / period
    g = (np.sin(k * X) * np.cos(k * Y)
         + np.sin(k * Y) * np.cos(k * Z)
         + np.sin(k * Z) * np.cos(k * X))

    # Solid where |g| < iso  ->  a sheet of finite thickness.
    # Convert wall_t to an iso level (rough linearisation: dg/dx ~ k).
    iso = k * wall_t / 2

    # Marching cubes on (|g| - iso) gives the boundary of the thick sheet.
    # Pad the field boundary with a large positive value so MC closes the
    # gyroid surfaces at the volume edges — otherwise the mesh has open ends
    # and isn't watertight, and manifold3d silently returns empty on boolean.
    field = np.abs(g) - iso
    # Close the surfaces at the volume boundary so MC produces a watertight
    # mesh. Use a modest positive value (well above iso, well below absurd) —
    # a huge value creates wild interpolation gradients and degenerate tris.
    bp = iso + 1.0
    field[0, :, :] = field[-1, :, :] = bp
    field[:, 0, :] = field[:, -1, :] = bp
    field[:, :, 0] = field[:, :, -1] = bp
    verts, faces, _, _ = measure.marching_cubes(
        field, level=0.0, spacing=(xs[1] - xs[0], ys[1] - ys[0], zs[1] - zs[0])
    )
    verts += lo
    infill = trimesh.Trimesh(vertices=verts, faces=faces, process=True)

    clipped = to_manifold(infill) ^ to_manifold(clip_volume)
    return from_manifold(clipped)
