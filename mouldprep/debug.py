"""Debug instrumentation: dump numbers + save PNG cross-sections.

Run `mouldprep debug <input.stl> [<output.stl>]` to:
  - Print back-direction detection table, back-plane Z, footprint, and the
    proposed waffle bar positions.
  - Save PNG slices through the back panel for both input and output so we
    can visually inspect what the cutter saw vs what landed in the STL.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import trimesh
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from .meshio import load_solid, ensure_watertight
from .detect import detect_back_direction, detect_back_plane, alignment_rotation


def diagnose(input_stl: Path, output_stl: Path | None = None,
             debug_dir: Path = Path("debug"),
             cell: float = 12.0, rib_width: float = 3.0, margin: float = 6.0) -> None:
    debug_dir.mkdir(exist_ok=True, parents=True)

    solid = ensure_watertight(load_solid(input_stl))
    back_dir, _ = detect_back_direction(solid)
    print(f"Back direction (world frame): {tuple(float(x) for x in back_dir)}")

    R = alignment_rotation(back_dir)
    solid_c = solid.copy()
    solid_c.apply_transform(R)
    print(f"Rotated bounds: lo={solid_c.bounds[0]} hi={solid_c.bounds[1]}")

    plane = detect_back_plane(solid_c, np.array([0, 0, -1.0]))
    back_z = -plane.offset
    print(f"\nBack plane (rotated frame):")
    print(f"  panel z          = {back_z:.3f}")
    print(f"  panel face count = {plane.face_count}")
    print(f"  panel area       = {plane.area:.1f} mm²")
    print(f"  footprint min    = {plane.footprint_min}")
    print(f"  footprint max    = {plane.footprint_max}")
    print(f"  footprint span   = {plane.footprint_max - plane.footprint_min}")

    # Compute the bars that cut_waffle would generate, for visualisation.
    bars = _proposed_bars(plane.footprint_min, plane.footprint_max,
                          cell=cell, rib_width=rib_width, margin=margin)
    print(f"\nProposed waffle bars: {len(bars)} total")
    if bars:
        for b in bars[:4]:
            print(f"  {b}")
        if len(bars) > 4:
            print(f"  ... ({len(bars) - 4} more)")

    # Render slices in the rotated frame.
    _render_back_slice(
        solid_c, back_z, bars, debug_dir / "input_back_slice.png",
        title=f"Input — slice at z = back_z + 0.5 ({back_z + 0.5:.2f})",
        z_offset=0.5,
        panel_box=(plane.footprint_min, plane.footprint_max),
    )

    if output_stl and Path(output_stl).exists():
        out = trimesh.load(output_stl, force="mesh")
        out_c = out.copy()
        out_c.apply_transform(R)
        print(f"\nOutput rotated bounds: lo={out_c.bounds[0]} hi={out_c.bounds[1]}")
        _render_back_slice(
            out_c, back_z, bars, debug_dir / "output_back_slice.png",
            title=f"Output — slice at z = back_z + 0.5 ({back_z + 0.5:.2f})",
            z_offset=0.5,
            panel_box=(plane.footprint_min, plane.footprint_max),
        )
        _render_back_slice(
            out_c, back_z, bars, debug_dir / "output_back_slice_high.png",
            title=f"Output — slice at z = back_z + 2.5 ({back_z + 2.5:.2f}) (above waffle floor)",
            z_offset=2.5,
            panel_box=(plane.footprint_min, plane.footprint_max),
        )
        # Vertical (XZ) slice through a row of pockets — shows pocket bores,
        # cavity, gyroid, and front skin in one cross-section.
        if bars:
            # pick a y near the middle of the panel
            y_centres = sorted({(b[2] + b[4]) / 2 for b in bars})
            y_slice = y_centres[len(y_centres) // 2]
            _render_vertical_slice(
                out_c, y_slice, debug_dir / "output_vertical_slice.png",
                title=f"Output — vertical XZ slice at y = {y_slice:.2f}",
                back_z=back_z,
            )


def _proposed_bars(fmin, fmax, cell, rib_width, margin):
    """Replicate cut_waffle's pocket-grid layout — returns (x0,y0,x1,y1) rects."""
    slot_w = cell - rib_width
    inner_min = np.asarray(fmin) + margin
    inner_max = np.asarray(fmax) - margin
    span = inner_max - inner_min
    bars = []
    if np.any(span <= cell):
        return bars
    nx = int(span[0] // cell)
    ny = int(span[1] // cell)
    pad_x = (span[0] - nx * cell) / 2 + (cell - slot_w) / 2
    pad_y = (span[1] - ny * cell) / 2 + (cell - slot_w) / 2
    x0 = inner_min[0] + pad_x
    y0 = inner_min[1] + pad_y
    for ix in range(nx):
        for iy in range(ny):
            x = x0 + ix * cell
            y = y0 + iy * cell
            bars.append(("P", x, y, x + slot_w, y + slot_w))
    return bars


def _render_back_slice(mesh, back_z, bars, out_png, title, z_offset, panel_box):
    z = back_z + z_offset
    section = mesh.section(plane_origin=[0, 0, z], plane_normal=[0, 0, 1])
    fig, ax = plt.subplots(figsize=(12, 8))

    # Panel footprint (cyan dashed)
    fmin, fmax = panel_box
    ax.add_patch(Rectangle(fmin, fmax[0] - fmin[0], fmax[1] - fmin[1],
                           fill=False, edgecolor="cyan", linestyle="--",
                           label="panel footprint", linewidth=1.0))

    # Proposed bars (red translucent)
    for kind, x0, y0, x1, y1 in bars:
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0,
                               facecolor="red", alpha=0.25,
                               edgecolor="red", linewidth=0.5))

    # Plot the slice in WORLD x,y (don't use to_planar — it reprojects into
    # a local 2D frame and misaligns with our overlay).
    if section is not None:
        for entity in section.entities:
            pts = entity.discrete(section.vertices)  # Nx3 world coords
            ax.plot(pts[:, 0], pts[:, 1], "k-", linewidth=0.8)
    else:
        ax.text(0.5, 0.5, "no intersection at this Z",
                transform=ax.transAxes, ha="center")

    ax.set_aspect("equal")
    ax.set_title(title)
    ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)
    print(f"Saved {out_png}")


def _render_vertical_slice(mesh, y, out_png, title, back_z):
    section = mesh.section(plane_origin=[0, y, 0], plane_normal=[0, 1, 0])
    fig, ax = plt.subplots(figsize=(14, 6))
    if section is not None:
        for entity in section.entities:
            pts = entity.discrete(section.vertices)
            ax.plot(pts[:, 0], pts[:, 2], "k-", linewidth=0.6)
    ax.axhline(back_z, color="cyan", linestyle="--", linewidth=0.8, label=f"back_z = {back_z:.1f}")
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.set_xlabel("x (mm)"); ax.set_ylabel("z (mm)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)
    print(f"Saved {out_png}")
