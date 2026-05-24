# mouldprep

Turn a solid STL into a printable shell for silicone moulding:

1. **Shell** — voxel-erode the input by the wall thickness and subtract, with one face cut open for pouring.
2. **Waffle** — subtract a crossed-slot grid from the back face to save material and reduce warp.
3. **Infill** — fill the cavity with a clipped gyroid TPMS: arched, self-supporting, with continuous drain channels in every direction.
4. **Drains** *(optional)* — drill cylindrical holes at the lowest points of the cavity given a chosen pour orientation.

## Install (dev)

```bash
pip install -e .
```

## Use

```bash
mouldprep part.stl mould.stl --wall 3 --waffle-cell 12 --infill-period 15 --drains 2
```

## Stack

- `trimesh` — STL I/O, voxelisation, geometry plumbing
- `manifold3d` — robust CSG (the boolean ops that would otherwise eat your weekend)
- `scikit-image` — marching cubes for the gyroid
- `pymeshfix` — repair non-watertight inputs
- `typer` + `rich` — CLI

## Known rough edges (deliberately simple first pass)

- `cut_waffle` assumes the back face is axis-aligned (top/bottom). For a tilted
  back face: rotate into the back-face frame, cut, rotate back.
- `shell_solid` opens the face with a slab cut spanning the bbox; for organic
  parts you probably want the opening to follow the part silhouette.
- The cavity used to clip the gyroid is `solid - shelled` — fine for symmetric
  parts, but if you've already waffled the shell the cavity is unaffected
  (waffle is on the *outside*).
- `manifold3d` boolean cost scales with mesh complexity. For dense gyroids on
  large parts, drop `infill_resolution` first; voxel-based intersection
  (OpenVDB) is the next escape hatch.

## What to verify first

Run on a simple shape (sphere, cube with a bump) and inspect each intermediate
in `meshlab`/`f3d` before chaining them. The shell and drain stages are
boring; the waffle depth-vs-wall-thickness interaction and the gyroid clip
are where bugs hide.
