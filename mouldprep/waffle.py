"""Cut a waffle/rib pattern into the back face of the mould shell.

Expects the shell oriented with the back face along -Z, AND requires the
caller to pass the actual back-panel Z plus its XY footprint (so we anchor
slots to the panel surface and leave a sealing margin around the edge).
"""
from __future__ import annotations
import numpy as np
import trimesh
from shapely.geometry import box as shapely_box
from .meshio import to_manifold, from_manifold


def _rounded_pocket(w: float, h: float, depth: float, radius: float,
                    cx: float, cy: float, cz: float) -> trimesh.Trimesh:
    """Rounded-rect prism centred on (cx, cy, cz)."""
    r = min(radius, w / 2 - 1e-3, h / 2 - 1e-3)
    inner = shapely_box(r, r, w - r, h - r)
    poly = inner.buffer(r, resolution=6)
    prism = trimesh.creation.extrude_polygon(poly, height=depth)
    prism.apply_translation([cx - w / 2, cy - h / 2, cz - depth / 2])
    return prism


def _pocket_blocked_by_exclusion(cx, cy, slot_w, exclusion_zones):
    """True if a pocket centred at (cx, cy) overlaps any exclusion circle."""
    if not exclusion_zones:
        return False
    pocket_radius = slot_w * 0.5 * np.sqrt(2)  # corner distance from centre
    for ex_cx, ex_cy, ex_r in exclusion_zones:
        dx, dy = cx - ex_cx, cy - ex_cy
        if (dx * dx + dy * dy) ** 0.5 < ex_r + pocket_radius:
            return True
    return False


def make_rib_anchor(
    back_z: float,
    wall_thickness: float,
    footprint_min: np.ndarray,
    footprint_max: np.ndarray,
    cell: float = 12.0,
    rib_width: float = 3.0,
    margin: float = 6.0,
    corner_radius: float = 1.5,
    anchor_height: float = 1.0,
    exclusion_zones: list | None = None,
) -> trimesh.Trimesh | None:
    """A thin layer sitting just inside the cavity over the rib grid.

    Extends the rib grid `anchor_height` mm into the cavity, with pocket-shaped
    holes so drainage is preserved. Gyroid struts that brush near the back
    wall fuse into this layer instead of leaving a print-in-air gap.
    """
    slot_w = cell - rib_width
    inner_min = np.asarray(footprint_min, float) + margin
    inner_max = np.asarray(footprint_max, float) - margin
    span = inner_max - inner_min
    if np.any(span <= cell):
        return None

    z_lo = back_z + wall_thickness
    z_hi = z_lo + anchor_height

    slab = trimesh.creation.box(
        extents=(span[0], span[1], anchor_height),
        transform=trimesh.transformations.translation_matrix([
            (inner_min[0] + inner_max[0]) / 2,
            (inner_min[1] + inner_max[1]) / 2,
            (z_lo + z_hi) / 2,
        ]),
    )

    # Subtract the pocket footprint so drainage stays open through pockets.
    slab_m = to_manifold(slab)
    nx = int(span[0] // cell)
    ny = int(span[1] // cell)
    pad_x = (span[0] - nx * cell) / 2 + (cell - slot_w) / 2
    pad_y = (span[1] - ny * cell) / 2 + (cell - slot_w) / 2
    x0 = inner_min[0] + pad_x
    y0 = inner_min[1] + pad_y
    for ix in range(nx):
        for iy in range(ny):
            cx = x0 + ix * cell + slot_w / 2
            cy = y0 + iy * cell + slot_w / 2
            if _pocket_blocked_by_exclusion(cx, cy, slot_w, exclusion_zones):
                continue
            hole = _rounded_pocket(
                w=slot_w, h=slot_w, depth=anchor_height + 0.2,
                radius=corner_radius, cx=cx, cy=cy, cz=(z_lo + z_hi) / 2,
            )
            slab_m = slab_m - to_manifold(hole)

    return from_manifold(slab_m)


def make_pocket_cutter(
    back_z: float,
    footprint_min: np.ndarray,
    footprint_max: np.ndarray,
    cell: float = 12.0,
    rib_width: float = 3.0,
    depth: float = 4.0,
    margin: float = 6.0,
    corner_radius: float = 1.5,
    exclusion_zones: list | None = None,
):
    """Return the list of pocket meshes (or [] if nothing fits). Caller does
    the boolean — that lets us subtract pockets from (shell + gyroid) rather
    than shell alone, so they clear any gyroid behind them."""
    slot_w = cell - rib_width
    if slot_w <= 0:
        raise ValueError("rib_width must be < cell")

    inner_min = np.asarray(footprint_min, float) + margin
    inner_max = np.asarray(footprint_max, float) - margin
    span = inner_max - inner_min
    if np.any(span <= cell):
        return []

    z_lo = back_z - 1.0
    z_hi = back_z + depth
    z_centre = (z_lo + z_hi) / 2
    z_extent = z_hi - z_lo

    nx = int(span[0] // cell)
    ny = int(span[1] // cell)
    pad_x = (span[0] - nx * cell) / 2 + (cell - slot_w) / 2
    pad_y = (span[1] - ny * cell) / 2 + (cell - slot_w) / 2
    x0 = inner_min[0] + pad_x
    y0 = inner_min[1] + pad_y

    pockets = []
    for ix in range(nx):
        for iy in range(ny):
            cx = x0 + ix * cell + slot_w / 2
            cy = y0 + iy * cell + slot_w / 2
            if _pocket_blocked_by_exclusion(cx, cy, slot_w, exclusion_zones):
                continue
            pockets.append(_rounded_pocket(
                w=slot_w, h=slot_w, depth=z_extent,
                radius=corner_radius, cx=cx, cy=cy, cz=z_centre,
            ))
    return pockets


def cut_waffle(
    shell: trimesh.Trimesh,
    back_z: float,
    footprint_min: np.ndarray,
    footprint_max: np.ndarray,
    cell: float = 12.0,
    rib_width: float = 3.0,
    depth: float = 4.0,
    margin: float = 6.0,
    corner_radius: float = 1.5,
) -> trimesh.Trimesh:
    """Convenience: subtract pockets from a shell mesh only. Pipeline uses
    make_pocket_cutter + manual subtraction so pockets clear gyroid behind them."""
    pockets = make_pocket_cutter(
        back_z, footprint_min, footprint_max,
        cell=cell, rib_width=rib_width, depth=depth,
        margin=margin, corner_radius=corner_radius,
    )
    if not pockets:
        return shell
    result = to_manifold(shell)
    for p in pockets:
        result = result - to_manifold(p)
    return from_manifold(result)
