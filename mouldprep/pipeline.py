"""End-to-end orchestration.

Convention: we rotate the input so the *back* face points along -Z, run the
pipeline in that canonical frame, then rotate the output back. This keeps
shell/waffle/drain code axis-aligned regardless of how the STL was authored.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
import trimesh
from .meshio import load_solid, ensure_watertight, save_stl, to_manifold, from_manifold
from .detect import detect_back_direction, detect_back_plane, detect_back_holes, detect_back_holes_with_depth, alignment_rotation
from .shell import shell_solid, inner_cavity
from .waffle import make_pocket_cutter, make_rib_anchor
from .infill import gyroid_infill
from .drains import drill_holes, auto_drain_points


@dataclass
class MouldConfig:
    wall_thickness: float = 3.0

    # If None, auto-detect. Otherwise pass a 3-vector pointing outward from
    # the back face (e.g. (0,-1,0) for the RedRak example).
    back_direction: np.ndarray | None = None

    waffle_cell: float = 12.0
    waffle_rib: float = 3.0
    waffle_depth: float = 4.0       # >= wall_thickness => pockets cut through to cavity
    waffle_margin: float = 6.0      # untouched border around the panel
    waffle_corner_radius: float = 1.5
    rib_anchor_height: float = 1.0    # extra material above ribs into cavity, for gyroid anchoring
    hole_exclusion_margin: float = 5.0  # extra ring around each detected back-face hole where pockets are skipped

    infill: bool = True
    infill_period: float = 20.0     # ~20% density with 2mm strut for cell size
    infill_wall: float = 2.0
    infill_resolution: float = 1.0  # finer sampling => smoother gyroid surfaces

    drain_count: int = 0
    drain_diameter: float = 2.0


@dataclass
class MouldResult:
    mesh: trimesh.Trimesh
    back_direction: np.ndarray       # what we used (auto-detected or supplied)
    detection_report: list[dict]     # per-axis stats from detect_back_face


def prepare_mould(input_stl: Path, output_stl: Path, cfg: MouldConfig) -> MouldResult:
    solid = ensure_watertight(load_solid(input_stl))

    # Choose back direction.
    if cfg.back_direction is None:
        back_dir, report = detect_back_direction(solid)
    else:
        back_dir = np.asarray(cfg.back_direction, float)
        back_dir /= np.linalg.norm(back_dir)
        _, report = detect_back_direction(solid)

    # Rotate into canonical frame (back -> -Z).
    R = alignment_rotation(back_dir)
    solid_c = solid.copy()
    solid_c.apply_transform(R)

    # Now resolve the back PLANE in the canonical frame: direction is -Z,
    # so back_z = -plane_offset (plane equation: -Z dot x = offset => z = -offset).
    plane = detect_back_plane(solid_c, np.array([0, 0, -1.0]))
    back_z = -plane.offset

    # Detect back-face screw holes (with depth via raycast).
    holes_with_depth = detect_back_holes_with_depth(solid_c, back_z)
    exclusion_zones = [(cx, cy, r + cfg.hole_exclusion_margin)
                       for (cx, cy, r, _d) in holes_with_depth]

    # 1. Shell (closed; uncured resin will escape via the waffle pockets)
    shelled = shell_solid(solid_c, cfg.wall_thickness, open_back=False)

    # 2. Gyroid infill (before waffle cut, so pockets can carve clean
    #    channels through it). Clip against the original smooth solid, not
    #    the voxel-staircased cavity — far fewer sliver triangles.
    if cfg.infill:
        infill_mesh = gyroid_infill(
            solid_c,
            period=cfg.infill_period,
            wall_t=cfg.infill_wall,
            resolution=cfg.infill_resolution,
        )
        body_m = to_manifold(shelled) + to_manifold(infill_mesh)
    else:
        body_m = to_manifold(shelled)

    # 2b. Rib anchors — thin layer extending the rib grid into the cavity so
    #     gyroid sheets that come near the back wall fuse into it instead of
    #     leaving a floating gap. Pockets are pre-cut so drainage is preserved.
    if cfg.rib_anchor_height > 0:
        anchor = make_rib_anchor(
            back_z=back_z,
            wall_thickness=cfg.wall_thickness,
            footprint_min=plane.footprint_min,
            footprint_max=plane.footprint_max,
            cell=cfg.waffle_cell,
            rib_width=cfg.waffle_rib,
            margin=cfg.waffle_margin,
            corner_radius=cfg.waffle_corner_radius,
            anchor_height=cfg.rib_anchor_height,
            exclusion_zones=exclusion_zones,
        )
        if anchor is not None:
            body_m = body_m + to_manifold(anchor)

    # 3. Waffle pockets — subtract LAST so they clear through wall AND gyroid.
    pockets = make_pocket_cutter(
        back_z=back_z,
        footprint_min=plane.footprint_min,
        footprint_max=plane.footprint_max,
        cell=cfg.waffle_cell,
        rib_width=cfg.waffle_rib,
        depth=cfg.waffle_depth,
        margin=cfg.waffle_margin,
        corner_radius=cfg.waffle_corner_radius,
        exclusion_zones=exclusion_zones,
    )
    for p in pockets:
        body_m = body_m - to_manifold(p)

    # Re-drill each screw hole so it isn't sealed by added material:
    #   - voxel erosion adds a ~wall_t cap below blind holes
    #   - the rib anchor covers the hole from inside
    #   - gyroid material can land in the hole column
    # For blind holes, drill to depth + wall_t + epsilon. For through-holes
    # (depth=None), drill all the way through the part.
    front_z = float(solid_c.bounds[1][2])
    for (cx, cy, r, depth) in holes_with_depth:
        z_lo = back_z - 1.0
        if depth is None:
            z_hi = front_z + 1.0   # through-hole: cut entire column
        else:
            z_hi = back_z + depth + cfg.wall_thickness + 1.0
        h = z_hi - z_lo
        cyl = trimesh.creation.cylinder(
            radius=r + 0.1, height=h, sections=32,
            transform=trimesh.transformations.translation_matrix(
                [cx, cy, (z_lo + z_hi) / 2]),
        )
        body_m = body_m - to_manifold(cyl)

    combined_m = body_m

    # 4. Drains through the back (-Z out)
    if cfg.drain_count > 0:
        # Use the eroded cavity to find low points along -Z (i.e. closest to back).
        cavity = inner_cavity(solid_c, cfg.wall_thickness)
        points = auto_drain_points(cavity, gravity=(0, 0, -1), n=cfg.drain_count)
        combined = drill_holes(from_manifold(combined_m), points,
                               diameter=cfg.drain_diameter)
    else:
        combined = from_manifold(combined_m)

    # Rotate back to original orientation.
    combined.apply_transform(np.linalg.inv(R))

    save_stl(combined, output_stl)
    return MouldResult(mesh=combined, back_direction=back_dir, detection_report=report)
