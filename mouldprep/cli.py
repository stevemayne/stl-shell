"""Typer CLI."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import typer
from rich import print
from rich.table import Table
from .pipeline import prepare_mould, MouldConfig
from .meshio import load_solid, ensure_watertight
from .detect import detect_back_direction as detect_back_face
from .debug import diagnose

app = typer.Typer(add_completion=False)


def _parse_dir(s: str | None) -> np.ndarray | None:
    if s is None:
        return None
    parts = [float(x) for x in s.replace(",", " ").split()]
    if len(parts) != 3:
        raise typer.BadParameter("back-direction must be 'x y z' or 'x,y,z'")
    return np.array(parts)


def _print_report(report: list[dict], chosen: np.ndarray) -> None:
    t = Table(title="Back-face detection")
    for col in ("dir", "area", "faces", "proj_std", "score", ""):
        t.add_column(col)
    for r in report:
        marker = "<-- chosen" if np.allclose(r["dir"], chosen) else ""
        t.add_row(
            f"{tuple(int(x) for x in r['dir'])}",
            f"{r['area']:.0f}", f"{r['faces']}",
            f"{r['std']:.2f}", f"{r['score']:.1f}", marker,
        )
    print(t)


@app.command()
def inspect(input_stl: Path = typer.Argument(..., exists=True)):
    """Just run back-face detection and print the report — no output STL."""
    solid = ensure_watertight(load_solid(input_stl))
    d, report = detect_back_face(solid)
    _print_report(report, d)
    print(f"[bold green]back direction:[/bold green] {tuple(int(x) for x in d)}")


@app.command()
def prepare(
    input_stl: Path = typer.Argument(..., exists=True, readable=True),
    output_stl: Path = typer.Argument(...),
    wall: float = 3.0,
    back: str = typer.Option(None, help="Override back direction, e.g. '0 -1 0'"),
    waffle_cell: float = 12.0,
    waffle_rib: float = 3.0,
    waffle_depth: float = 4.0,
    waffle_margin: float = 6.0,
    waffle_corner_radius: float = 1.5,
    hole_margin: float = 5.0,
    infill: bool = True,
    infill_period: float = 20.0,
    infill_wall: float = 2.0,
    infill_resolution: float = 1.0,
    drains: int = 0,
    drain_diameter: float = 2.0,
):
    cfg = MouldConfig(
        wall_thickness=wall,
        back_direction=_parse_dir(back),
        waffle_cell=waffle_cell, waffle_rib=waffle_rib, waffle_depth=waffle_depth,
        waffle_margin=waffle_margin, waffle_corner_radius=waffle_corner_radius,
        hole_exclusion_margin=hole_margin,
        infill=infill,
        infill_period=infill_period, infill_wall=infill_wall,
        infill_resolution=infill_resolution,
        drain_count=drains, drain_diameter=drain_diameter,
    )
    print(f"[bold]mouldprep[/bold] {input_stl} -> {output_stl}")
    result = prepare_mould(input_stl, output_stl, cfg)
    _print_report(result.detection_report, result.back_direction)
    print(f"[green]wrote[/green] {output_stl}")


@app.command()
def debug(
    input_stl: Path = typer.Argument(..., exists=True),
    output_stl: Path = typer.Argument(None),
    cell: float = 12.0,
    rib_width: float = 3.0,
    margin: float = 6.0,
    debug_dir: Path = Path("debug"),
):
    """Dump back-plane numbers + save PNG slices for visual inspection."""
    diagnose(input_stl, output_stl, debug_dir=debug_dir,
             cell=cell, rib_width=rib_width, margin=margin)


if __name__ == "__main__":
    app()
