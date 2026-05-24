"""Detect the back face of a mould piece.

Two-stage:
  1. detect_back_direction — score each of ±X/±Y/±Z by aligned area / planarity.
  2. detect_back_plane     — within that direction, pick the single largest
                             coplanar cluster of faces (same plane offset).
                             Returns the plane's signed distance from origin
                             along the back direction AND a 2D footprint
                             (axis-aligned bbox in the plane).

Working with a *plane* (not just a direction) is what lets the waffle cutter
anchor at the actual back-panel surface and leave a sealing margin around the
panel boundary.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import trimesh

AXES = [
    np.array([ 1, 0, 0]), np.array([-1, 0, 0]),
    np.array([ 0, 1, 0]), np.array([ 0,-1, 0]),
    np.array([ 0, 0, 1]), np.array([ 0, 0,-1]),
]


@dataclass
class BackPlane:
    direction: np.ndarray        # unit vector, outward from the back
    offset: float                # plane equation: direction · x = offset
    footprint_min: np.ndarray    # 2D min (in the plane's two non-normal axes)
    footprint_max: np.ndarray    # 2D max
    area: float
    face_count: int


def detect_back_direction(mesh: trimesh.Trimesh, alignment_threshold: float = 0.95):
    n = mesh.face_normals
    A = mesh.area_faces
    C = mesh.triangles_center

    report = []
    best, best_score = None, -np.inf
    for d in AXES:
        mask = (n @ d) > alignment_threshold
        if mask.sum() == 0:
            report.append({"dir": d, "area": 0.0, "faces": 0, "std": np.inf, "score": -np.inf})
            continue
        area = float(A[mask].sum())
        std = float((C[mask] @ d).std()) + 1e-3
        score = area / std
        report.append({"dir": d, "area": area, "faces": int(mask.sum()), "std": std, "score": score})
        if score > best_score:
            best_score, best = score, d
    return best.astype(float), report


def detect_back_plane(mesh: trimesh.Trimesh, direction: np.ndarray,
                       alignment_threshold: float = 0.95,
                       plane_tol: float = 0.5) -> BackPlane:
    """Within faces aligned with `direction`, find the largest coplanar cluster.

    plane_tol: faces are considered coplanar if their centroid offsets agree
               within this many mm.
    """
    d = np.asarray(direction, dtype=float)
    d /= np.linalg.norm(d)
    n = mesh.face_normals
    A = mesh.area_faces
    C = mesh.triangles_center

    mask = (n @ d) > alignment_threshold
    if mask.sum() == 0:
        raise ValueError(f"No faces aligned with {direction}")

    offs = C[mask] @ d
    areas = A[mask]
    face_indices = np.where(mask)[0]

    # 1-D clustering by offset: bin into plane_tol-wide buckets, pick the
    # bucket with the largest total area.
    bins = np.round(offs / plane_tol).astype(int)
    unique, inv = np.unique(bins, return_inverse=True)
    bucket_area = np.zeros(len(unique))
    for i, a in enumerate(areas):
        bucket_area[inv[i]] += a
    best_bucket = int(np.argmax(bucket_area))
    chosen = inv == best_bucket

    offset = float(offs[chosen].mean())

    # Footprint from the actual VERTICES of chosen triangles (centroids would
    # under-report the extent for a panel made of a few large triangles).
    chosen_faces = mesh.faces[face_indices[chosen]]
    chosen_verts = mesh.vertices[np.unique(chosen_faces.ravel())]
    axis_idx = int(np.argmax(np.abs(d)))
    other = [i for i in range(3) if i != axis_idx]
    fmin = chosen_verts[:, other].min(axis=0)
    fmax = chosen_verts[:, other].max(axis=0)

    return BackPlane(
        direction=d,
        offset=offset,
        footprint_min=fmin,
        footprint_max=fmax,
        area=float(areas[chosen].sum()),
        face_count=int(chosen.sum()),
    )


def alignment_rotation(back_direction: np.ndarray) -> np.ndarray:
    d = np.asarray(back_direction, dtype=float)
    d /= np.linalg.norm(d)
    target = np.array([0.0, 0.0, -1.0])
    axis = np.cross(d, target)
    a = np.linalg.norm(axis)
    if a < 1e-9:
        if np.dot(d, target) > 0:
            return np.eye(4)
        return trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0])
    angle = np.arccos(np.clip(np.dot(d, target), -1, 1))
    return trimesh.transformations.rotation_matrix(angle, axis / a)


def detect_back_holes(mesh: trimesh.Trimesh, back_z: float,
                       slice_offset: float = 0.5):
    """Return [(cx, cy, equiv_radius), ...] for holes pierced through the back."""
    section = mesh.section(plane_origin=[0, 0, back_z + slice_offset],
                            plane_normal=[0, 0, 1])
    if section is None:
        return []
    planar, T_3d = section.to_2D()
    from shapely.geometry import Polygon
    holes = []
    for poly in planar.polygons_full:
        for interior in poly.interiors:
            ip = Polygon(interior)
            cx, cy = ip.centroid.x, ip.centroid.y
            equiv_r = float(np.sqrt(ip.area / np.pi))
            world = T_3d @ np.array([cx, cy, 0.0, 1.0])
            holes.append((float(world[0]), float(world[1]), equiv_r))
    return holes


def detect_back_holes_with_depth(mesh: trimesh.Trimesh, back_z: float):
    """Like detect_back_holes, but also raycasts each hole to find its bottom Z.

    Returns [(cx, cy, radius, depth), ...] where depth is mm below the back
    face that the original hole reaches. depth=None if no hit (through-hole).
    """
    base = detect_back_holes(mesh, back_z)
    out = []
    for (cx, cy, r) in base:
        origin = np.array([[cx, cy, back_z - 1.0]])
        direction = np.array([[0.0, 0.0, 1.0]])
        locs, _, _ = mesh.ray.intersects_location(
            ray_origins=origin, ray_directions=direction)
        if len(locs) == 0:
            depth = None
        else:
            # First hit beyond the back face is the hole bottom (the ray passes
            # freely through the hole void until it hits material).
            z_hits = sorted(float(p[2]) for p in locs if p[2] > back_z + 0.01)
            depth = (z_hits[0] - back_z) if z_hits else None
        out.append((cx, cy, r, depth))
    return out


# Back-compat shim for cli.py / pipeline.py callers that just want a direction.
detect_back_face = detect_back_direction
