"""STL load/save and trimesh <-> manifold3d bridging."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import trimesh
import manifold3d as m3d


def load_solid(path: Path) -> trimesh.Trimesh:
    mesh = trimesh.load(path, force="mesh")
    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError(f"{path} did not load as a single mesh")
    return mesh


def ensure_watertight(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Repair if needed. pymeshfix is heavier than trimesh.repair but more robust."""
    if mesh.is_watertight:
        return mesh
    try:
        import pymeshfix
        v, f = pymeshfix.clean_from_arrays(mesh.vertices, mesh.faces)
        return trimesh.Trimesh(vertices=v, faces=f, process=True)
    except ImportError:
        trimesh.repair.fill_holes(mesh)
        trimesh.repair.fix_normals(mesh)
        return mesh


def to_manifold(mesh: trimesh.Trimesh) -> m3d.Manifold:
    """Trimesh -> manifold3d. Caller is responsible for watertightness."""
    return m3d.Manifold(m3d.Mesh(
        vert_properties=np.asarray(mesh.vertices, dtype=np.float32),
        tri_verts=np.asarray(mesh.faces, dtype=np.uint32),
    ))


def from_manifold(man: m3d.Manifold) -> trimesh.Trimesh:
    mesh = man.to_mesh()
    return trimesh.Trimesh(
        vertices=np.asarray(mesh.vert_properties[:, :3]),
        faces=np.asarray(mesh.tri_verts),
        process=False,
    )


def save_stl(mesh: trimesh.Trimesh, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(path)
