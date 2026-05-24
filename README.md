# mouldprep

Takes a solid STL of a silicone-mould piece and prepares it for resin
printing: hollows it out with a uniform wall, carves a waffle pattern into
the back for material savings and warp reduction, fills the cavity with a
self-supporting gyroid lattice anchored to the rib grid, and preserves any
screw-fixing holes through to the cavity. The interface (mould-detail) side
of the part is left untouched.

The motivation is the well-documented warping problem with large, near-solid
resin prints. By the time the part comes off the build plate, cure shrinkage
+ peel forces + uneven post-cure have bowed the parting face by enough to
break the silicone seal. The standard answer — hollow + lattice — is what
most slicers do, but baking it directly into the STL gives you control over
where the ribs go, which faces stay pristine, and how the infill interfaces
with the structural ribs.

## Pipeline

1. **Detect back direction** — score each of ±X/±Y/±Z by *aligned area /
   planarity*. The back face is the flattest, most strongly axis-aligned
   outward-facing region; the interface side carries small detailed faces
   and loses the score. Rotate the mesh into a canonical frame where the
   back faces -Z so every later step is axis-aligned.
2. **Detect back panel + footprint** — within the back direction, cluster
   triangles by their plane offset (1-D bucketing in mm steps) and pick the
   largest-area cluster. Compute the panel's XY footprint from the *vertices*
   of those triangles (centroids underestimate it for panels made of a few
   large triangles).
3. **Detect screw holes** — slice the mesh 0.5 mm inside the back face;
   any interior loops in the resulting 2D section are hole footprints. Cast
   a ray along each hole's axis to measure depth (or detect through-holes).
4. **Hollow shell** — voxelise the solid, fill enclosed voids, erode the
   binary matrix by `wall_thickness / voxel_pitch` voxels, marching-cubes
   back to a mesh, then boolean-subtract the eroded inner from the original
   solid. Result: a uniform shell that follows every original surface
   (including detail-side carvings) at the configured wall thickness.
5. **Gyroid infill** — sample the TPMS field
   `g(x,y,z) = sin(kx)·cos(ky) + sin(ky)·cos(kz) + sin(kz)·cos(kx)` (with
   `k = 2π/period`) on a voxel grid spanning the original solid's bbox.
   Take `|g| - iso = 0` as the iso-surface to produce a finite-thickness
   gyroid sheet, run marching cubes, and intersect with the original (smooth)
   solid mesh — *not* the voxel-staircased cavity, which would produce
   thousands of sliver triangles along every step. Union with the shell
   absorbs gyroid material outside the cavity.
6. **Rib anchors** — extrude the rib grid 1 mm *into* the cavity as a thin
   slab so gyroid sheets that approach the back wall fuse into solid
   material instead of leaving a print-in-air gap. The slab is pre-cut with
   the pocket pattern so drainage is preserved.
7. **Waffle pockets** — generate a grid of rounded-corner square pockets
   (slot width = cell − rib width) within the panel footprint, shrunk by a
   `margin` for a continuous sealing border. Skip any pocket that overlaps
   a detected screw-hole's exclusion zone. Subtract from the combined body
   *last* so pockets clear cleanly through wall, rib anchor, and any gyroid
   in their path. Pockets cut to `depth = wall + 1 mm`, so they punch
   through to the cavity — drainage windows.
8. **Re-drill screw holes** — voxel erosion seals blind holes with a
   `wall_thickness` cap of cavity-wall material, and the rib anchor covers
   through-holes from inside. Subtract a cylinder per detected hole, sized
   from the raycast depth, to reopen the passage.

The mesh is rotated back into the original orientation before saving.

## Install

Requires Python 3.10+. The project is managed with [uv](https://docs.astral.sh/uv/);
clone and run:

```bash
uv sync
```

Or with pip:

```bash
pip install -e .
```

## Use

Place a watertight STL in `stls/` (or anywhere).

```bash
# Prepare a mould from an input STL.
.venv/bin/python -m mouldprep.cli prepare stls/input.stl stls/output_mould.stl --wall 3

# Just run back-face detection (no output STL).
.venv/bin/python -m mouldprep.cli inspect stls/input.stl

# Dump numerical diagnostics and save PNG cross-sections of the back panel
# (input + output, plus a vertical slice through a row of pockets).
.venv/bin/python -m mouldprep.cli debug stls/input.stl stls/output_mould.stl
```

The default settings are tuned for a ~150 mm class mould piece printed in
ABS-like resin at 50 µm layer height. Useful overrides:

| Flag | Default | What |
| --- | --- | --- |
| `--wall` | 3 mm | Shell wall thickness. |
| `--back` | auto | Override detected back direction, e.g. `"0 -1 0"`. |
| `--waffle-cell` | 12 mm | Centre-to-centre pocket spacing. |
| `--waffle-rib` | 3 mm | Width of the rib between pockets. |
| `--waffle-depth` | 4 mm | Pocket depth (≥ wall to punch through). |
| `--waffle-margin` | 6 mm | Untouched sealing border around the panel. |
| `--waffle-corner-radius` | 1.5 mm | Pocket corner fillet. |
| `--rib-anchor-height` | 1 mm | Anchor extending the rib grid into the cavity. |
| `--hole-margin` | 5 mm | Extra unwaffled ring around each detected screw hole. |
| `--infill-period` | 20 mm | Gyroid cell size. |
| `--infill-wall` | 2 mm | Gyroid sheet thickness. |
| `--infill-resolution` | 1 mm | SDF voxel pitch for gyroid sampling (smaller = smoother, slower). |
| `--no-infill` | off | Skip gyroid for fast iteration on shell/waffle changes. |

## Stack

- [trimesh](https://trimesh.org/) — STL I/O, voxelisation, mesh sectioning,
  raycasting, primitive creation. The workhorse for everything that isn't a
  boolean.
- [manifold3d](https://github.com/elalish/manifold) — robust CSG. Booleans
  on triangle meshes are notoriously fragile; manifold's algorithm is the
  current best-in-class and is what e.g. OpenSCAD now uses internally. Note
  intersection is the `^` operator, not `&`.
- [scikit-image](https://scikit-image.org/) — marching cubes for the gyroid
  iso-surface extraction.
- [scipy.ndimage](https://docs.scipy.org/doc/scipy/reference/ndimage.html) —
  `binary_erosion` for the inward shell offset.
- [shapely](https://shapely.readthedocs.io/) + [rtree](https://rtree.readthedocs.io/) —
  2D polygon ops used in screw-hole detection (identifying interior loops in
  back-face cross-sections) and for the rounded-rectangle pocket footprints
  (`extrude_polygon` via shapely's `buffer`).
- [pymeshfix](https://pymeshfix.pyvista.org/) — repair non-watertight inputs
  before the pipeline tries to boolean them.
- [matplotlib](https://matplotlib.org/) — debug renders (back-face slices,
  vertical XZ cross-sections).
- [typer](https://typer.tiangolo.com/) + [rich](https://rich.readthedocs.io/) — CLI.

## Reading on the algorithms

- **Gyroid TPMS for lightweight infill** —
  [Han & Che, *An overview of materials with triply periodic minimal surfaces…* (2018)](https://doi.org/10.1002/adem.201800213)
  surveys why gyroids end up everywhere in additive manufacturing
  (self-supporting, isotropic, continuous channels). Lots of pictures.
- **Marching cubes** —
  [Lorensen & Cline, *Marching cubes: a high resolution 3D surface construction algorithm* (1987)](https://dl.acm.org/doi/10.1145/37402.37422)
  is the original paper. scikit-image's implementation uses the
  [Lewiner et al. variant (2003)](https://www.tandfonline.com/doi/abs/10.1080/10867651.2003.10487582)
  which fixes the topology ambiguities.
- **Manifold mesh booleans** —
  [Liang et al., *Manifold: an exact CSG library* (2023, SIGGRAPH talk)](https://github.com/elalish/manifold/blob/master/docs/manifold_library.pdf)
  describes the algorithm. The TL;DR is that they reformulate exact CSG to
  use only positional vertex comparisons, avoiding the floating-point
  cliffs of edge–face intersection tests.
- **Voxel morphology for offsetting** — Minkowski-style offset on triangle
  meshes is hard; voxelise → binary erode/dilate → marching-cubes-back is
  the pragmatic dodge most CAM software uses. See e.g.
  [OpenVDB's level-set documentation](https://www.openvdb.org/documentation/doxygen/levelSetFilter.html)
  for the production-grade version.
- **Silicone moulding from resin prints** — the
  [Formlabs casting silicone guide](https://formlabs.com/blog/casting-silicone-guide/)
  is the most thorough vendor write-up. For resin shrinkage and warp
  specifically,
  [Honza Mrázek's blog post](https://blog.honzamrazek.cz/2022/06/preventing-warping-of-resin-printed-pieces-alternative-way-of-fighting-resin-shrinkage/)
  is excellent.
- **Triangle mesh repair (when the input isn't watertight)** —
  [Attene, *A lightweight approach to repairing digitized polygon meshes* (2010)](https://www.cnr.it/people/marco.attene/Papers/MeshRepair.pdf)
  is the algorithm `pymeshfix` implements.

## Known limitations

- **Back face must be axis-aligned to one of ±X/±Y/±Z** for auto-detection
  to find it. Pass `--back "x y z"` to override for non-axis-aligned parts.
- **Voxel-staircase artefacts on the inner cavity** — the hollow shell's
  inner surface is voxel-derived, so it shows step-like ridges. The silicone
  never touches this surface, but it's cosmetically noisy. Increase shell
  voxel resolution at the cost of memory + time.
- **Gyroid resolution × part size** — `infill_resolution = 1 mm` on a 200 mm
  part is ~8 M voxels per sample; the boolean intersection takes the most
  time. Bump to 1.5 mm for fast iteration, drop to 0.75 mm for final.
- **Single-piece moulds only** — perimeter sealing ribs and bolt-clamp
  holes for two-part moulds aren't generated here. Add those in Fusion/your
  CAD of choice after running this.

## Tested on

A three-part Raktajino mug slip-casting mould (200 mm class) printed in
Elegoo ABS-like 2.0 on a Saturn 4 8K at 50 µm. The waffle pocket grid (12 mm
cell, 3 mm rib, 4 mm depth), 3 mm wall, 20 mm gyroid period, and 5 mm hole
exclusion margin produce mould pieces that come off the plate flat enough
to seal against silicone without clamping rings (though clamping always
helps).
