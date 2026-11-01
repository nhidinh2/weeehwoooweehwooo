"""Voxelize a mesh, sample vertex colors, and pack LEGO bricks per layer."""
from __future__ import annotations
from dataclasses import dataclass
import io

import numpy as np
import trimesh
from PIL import Image, ImageDraw

from .colors import nearest_color_index, LEGO_PALETTE

# LEGO unit geometry in millimeters
STUD_PITCH_XY_MM = 8.0
BRICK_HEIGHT_MM = 9.6

# Brick footprints to try, largest first. (width, depth) in studs.
BRICK_SIZES: list[tuple[int, int]] = [
    (2, 4), (4, 2),
    (2, 3), (3, 2),
    (2, 2),
    (1, 4), (4, 1),
    (1, 3), (3, 1),
    (1, 2), (2, 1),
    (1, 1),
]


@dataclass
class Brick:
    x: int       # stud X (min corner)
    y: int       # stud Y (min corner)
    z: int       # layer index (Z, 0 = bottom)
    w: int       # width in studs
    d: int       # depth in studs
    color_idx: int  # index into LEGO_PALETTE


@dataclass
class Model:
    bricks: list[Brick]
    size_x: int
    size_y: int
    size_z: int


def _sample_colors_for_voxels(
    mesh: trimesh.Trimesh,
    voxel_centers: np.ndarray,
) -> np.ndarray:
    """Return (N, 3) uint8 RGB for each voxel by nearest-point on mesh."""
    # trimesh.proximity.closest_point returns (points, distances, triangle_id)
    closest_pts, _, tri_ids = trimesh.proximity.closest_point(mesh, voxel_centers)

    visual = mesh.visual
    rgb = np.full((len(voxel_centers), 3), 200, dtype=np.uint8)  # default gray

    # 1) explicit per-face colors
    try:
        if hasattr(visual, "face_colors") and visual.face_colors is not None:
            fc = np.asarray(visual.face_colors)
            if fc.ndim == 2 and fc.shape[0] == len(mesh.faces):
                return fc[tri_ids, :3].astype(np.uint8)
    except Exception:
        pass

    # 2) explicit per-vertex colors
    try:
        if hasattr(visual, "vertex_colors") and visual.vertex_colors is not None:
            vc = np.asarray(visual.vertex_colors)
            if vc.ndim == 2 and vc.shape[0] == len(mesh.vertices):
                face_verts = mesh.faces[tri_ids]
                return vc[face_verts, :3].mean(axis=1).astype(np.uint8)
    except Exception:
        pass

    # 3) UV-mapped PBR texture (Hunyuan3D output uses this)
    try:
        sampled = _sample_uv_texture(mesh, closest_pts, tri_ids)
        if sampled is not None:
            return sampled
    except Exception:
        pass

    # 4) flat baseColorFactor (no texture, just a single PBR color)
    try:
        mat = getattr(visual, "material", None)
        bcf = getattr(mat, "baseColorFactor", None) if mat is not None else None
        if bcf is not None:
            bcf = np.asarray(bcf, dtype=float).reshape(-1)
            if bcf.size >= 3:
                flat = (bcf[:3] * 255.0).clip(0, 255).astype(np.uint8)
                rgb[:] = flat
                return rgb
    except Exception:
        pass

    return rgb


def _sample_uv_texture(
    mesh: trimesh.Trimesh,
    closest_pts: np.ndarray,
    tri_ids: np.ndarray,
    k_neighbors: int = 8,
) -> np.ndarray | None:
    """Sample the mesh's PBR baseColorTexture at the UV of each voxel center.

    Hunyuan-style meshes duplicate vertices at UV seams (same 3D position, two
    different UVs). Using the closest triangle's interpolated UV is fragile —
    the picked face often points to a stray "back" region of the atlas. We
    instead grab the K nearest *vertices* via the KD-tree, sample the texture
    at each of their UVs, and take the median RGB. Robust to UV-seam splits.
    """
    visual = mesh.visual
    uv = getattr(visual, "uv", None)
    if uv is None or len(uv) != len(mesh.vertices):
        return None
    mat = getattr(visual, "material", None)
    if mat is None:
        return None
    img = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
    if img is None:
        return None

    tex = np.asarray(img.convert("RGB"))  # (H, W, 3) uint8
    th, tw = tex.shape[:2]

    # K nearest vertices for each voxel center (closest_pts ≈ voxel surface point).
    k = min(k_neighbors, len(mesh.vertices))
    _, vert_idx = mesh.kdtree.query(closest_pts, k=k)
    if k == 1:
        vert_idx = vert_idx[:, None]

    # Sample texture at each neighbor vertex's UV.
    nbr_uv = uv[vert_idx]                                 # (N, k, 2)
    u = nbr_uv[..., 0] - np.floor(nbr_uv[..., 0])
    v = nbr_uv[..., 1] - np.floor(nbr_uv[..., 1])
    px = np.clip((u * tw).astype(int), 0, tw - 1)
    py = np.clip(((1.0 - v) * th).astype(int), 0, th - 1)
    nbr_rgb = tex[py, px]                                  # (N, k, 3)

    rgb = np.median(nbr_rgb, axis=1).astype(np.uint8)      # (N, 3)

    # Modulate by baseColorFactor if present (PBR spec: texture × factor).
    # trimesh stores it as uint8 [0,255]; the spec is float [0,1]. Normalize.
    bcf = getattr(mat, "baseColorFactor", None)
    if bcf is not None:
        bcf = np.asarray(bcf, dtype=float).reshape(-1)
        if bcf.size >= 3:
            if bcf[:3].max() > 1.0:
                bcf = bcf / 255.0
            if not np.allclose(bcf[:3], 1.0):
                rgb = (rgb.astype(float) * bcf[:3]).clip(0, 255).astype(np.uint8)

    return rgb


def voxelize_mesh(
    mesh: trimesh.Trimesh,
    target_studs: int = 40,
    hollow: bool = False,
    rotate_x: int = 0,
    rotate_y: int = 0,
    rotate_z: int = 0,
    forced_color_idx: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (occupancy[X,Y,Z] bool, color_idx[X,Y,Z] int16, -1 = empty)."""
    mesh = mesh.copy()

    # Orient: trimesh convention is usually Y-up for GLB, Z-up for STL.
    # We normalize so the tallest axis becomes Z.
    extents = mesh.extents
    tallest_axis = int(np.argmax(extents))
    if tallest_axis != 2:
        # swap axes so tallest is Z
        perm = [0, 1, 2]
        perm[2], perm[tallest_axis] = perm[tallest_axis], perm[2]
        T = np.eye(4)
        T[:3, :3] = np.eye(3)[perm]
        mesh.apply_transform(T)

    for axis, degrees in (
        ([1, 0, 0], rotate_x),
        ([0, 1, 0], rotate_y),
        ([0, 0, 1], rotate_z),
    ):
        if degrees:
            matrix = trimesh.transformations.rotation_matrix(
                np.deg2rad(degrees),
                axis,
            )
            mesh.apply_transform(matrix)

    # Center at origin and scale so Z-height in studs ≈ target_studs,
    # accounting for the different XY vs Z stud pitch (8mm vs 9.6mm).
    mesh.apply_translation(-mesh.bounds.mean(axis=0))
    z_height_mm = mesh.extents[2]
    scale = (target_studs * BRICK_HEIGHT_MM) / max(z_height_mm, 1e-9)
    mesh.apply_scale(scale)

    # Voxelize with anisotropic grid: XY step = 8mm, Z step = 9.6mm.
    # trimesh.voxelized only supports a scalar pitch, so we compensate by
    # squishing Z before voxelizing at XY pitch, then the resulting grid
    # has isotropic voxel indices that map to real LEGO units.
    squish = np.eye(4)
    squish[2, 2] = STUD_PITCH_XY_MM / BRICK_HEIGHT_MM
    mesh.apply_transform(squish)

    vox = mesh.voxelized(pitch=STUD_PITCH_XY_MM)
    if not hollow:
        vox = vox.fill()

    occ = vox.matrix.astype(bool)  # (nx, ny, nz) after trimesh conventions
    # trimesh returns matrix indexed (x, y, z) already
    if occ.size == 0 or not occ.any():
        return occ, np.full(occ.shape, -1, dtype=np.int16)

    # Voxel world-space centers (mm, in the squished frame — fine for color sampling
    # because we also squished the mesh).
    filled_idx = np.argwhere(occ)  # (N, 3)
    origin = vox.transform[:3, 3]
    pitch = STUD_PITCH_XY_MM
    centers = origin + filled_idx * pitch + pitch * 0.5

    if forced_color_idx is None:
        rgb = _sample_colors_for_voxels(mesh, centers)
        color_idx_flat = nearest_color_index(rgb)
    else:
        color_idx_flat = np.full(len(filled_idx), forced_color_idx, dtype=np.int16)

    color_grid = np.full(occ.shape, -1, dtype=np.int16)
    color_grid[filled_idx[:, 0], filled_idx[:, 1], filled_idx[:, 2]] = color_idx_flat

    return occ, color_grid


def _layer_seam_set(bricks: list[tuple[int, int, int, int, int]]) -> set[tuple[int, int]]:
    """Vertical brick edges as (x, y) grid-line points along brick perimeters.

    A seam shared with the layer above/below is a structural weak point.
    Edges on the outer boundary of the layer footprint are excluded by the caller
    (they're unavoidable).
    """
    s: set[tuple[int, int]] = set()
    for x, y, w, d, _ in bricks:
        for ex in (x, x + w):
            for ey in range(y, y + d + 1):
                s.add((ex, ey))
        for ey in (y, y + d):
            for ex in range(x, x + w + 1):
                s.add((ex, ey))
    return s


def _pack_layer(
    color_layer: np.ndarray,
    avoid_seams: set[tuple[int, int]] | None = None,
) -> list[tuple[int, int, int, int, int]]:
    """Greedy rectangle packing within each same-color region of a single Z-slice.

    color_layer: (W, D) int16, -1 = empty.
    avoid_seams: seam points from the previous layer; candidate placements that
    introduce a brick edge on one of those points are penalized so the packer
    prefers staggered seams (bricks straddle the joint below). Penalty is soft
    — coverage still wins over perfect staggering.
    """
    W, D = color_layer.shape
    used = np.zeros((W, D), dtype=bool)
    placed: list[tuple[int, int, int, int, int]] = []
    avoid_seams = avoid_seams or set()

    def candidate_seam_overlap(x: int, y: int, w: int, d: int) -> int:
        if not avoid_seams:
            return 0
        n = 0
        for ex in (x, x + w):
            for ey in range(y, y + d + 1):
                if (ex, ey) in avoid_seams:
                    n += 1
        for ey in (y, y + d):
            for ex in range(x, x + w + 1):
                if (ex, ey) in avoid_seams:
                    n += 1
        return n

    for x in range(W):
        for y in range(D):
            if used[x, y] or color_layer[x, y] < 0:
                continue
            c = int(color_layer[x, y])

            best: tuple[int, int, int] | None = None  # (-area, seams, idx)
            best_wd: tuple[int, int] | None = None
            for idx, (w, d) in enumerate(BRICK_SIZES):
                if x + w > W or y + d > D:
                    continue
                sub_color = color_layer[x:x + w, y:y + d]
                sub_used = used[x:x + w, y:y + d]
                if not (np.all(sub_color == c) and not sub_used.any()):
                    continue
                seams = candidate_seam_overlap(x, y, w, d)
                key = (-(w * d), seams, idx)
                if best is None or key < best:
                    best = key
                    best_wd = (w, d)

            if best_wd is None:
                used[x, y] = True
                placed.append((x, y, 1, 1, c))
            else:
                w, d = best_wd
                used[x:x + w, y:y + d] = True
                placed.append((x, y, w, d, c))

    return placed


def pack_bricks(color_grid: np.ndarray) -> Model:
    """Run greedy brick packing on every Z-layer, biasing against shared seams."""
    W, D, H = color_grid.shape
    bricks: list[Brick] = []
    prev_seams: set[tuple[int, int]] = set()

    for z in range(H):
        layer = color_grid[:, :, z]
        if not (layer >= 0).any():
            prev_seams = set()
            continue
        placed = _pack_layer(layer, avoid_seams=prev_seams)
        prev_seams = _layer_seam_set(placed)
        for x, y, w, d, c in placed:
            bricks.append(Brick(x=x, y=y, z=z, w=w, d=d, color_idx=c))

    return Model(bricks=bricks, size_x=W, size_y=D, size_z=H)


def pack_bricks_brickgpt(color_grid: np.ndarray) -> Model:
    """Pack via vendored BrickGPT mesh2brick (connectivity-aware, fixes shearing).

    BrickGPT's packer is monochrome — it operates on binary occupancy. We re-attach
    each output brick's color by taking the most common LEGO palette index among
    the source voxels in the brick's footprint (ties broken by lower index).
    """
    from .brickgpt import voxel2brick as _bgpt_voxel2brick

    W, D, H = color_grid.shape
    occ = color_grid >= 0
    if not occ.any():
        return Model(bricks=[], size_x=W, size_y=D, size_z=H)

    raw_bricks = _bgpt_voxel2brick(occ)

    bricks: list[Brick] = []
    for b in raw_bricks:
        # BrickGPT Brick: h spans x, w spans y, z is layer. Map to ours: w=h, d=w.
        sub = color_grid[b.x:b.x + b.h, b.y:b.y + b.w, b.z]
        sub = sub[sub >= 0]
        if sub.size == 0:
            continue
        vals, counts = np.unique(sub, return_counts=True)
        color_idx = int(vals[np.argmax(counts)])
        bricks.append(Brick(x=b.x, y=b.y, z=b.z, w=b.h, d=b.w, color_idx=color_idx))

    return Model(bricks=bricks, size_x=W, size_y=D, size_z=H)


def render_layer_images(model: Model, cell_px: int = 24) -> list[tuple[int, bytes]]:
    """Top-down PNG of every non-empty layer, with brick outlines and a stud dot.

    Returns [(z, png_bytes), ...] suitable for instructions or a zip download.
    Layer 0 (bottom) renders first. Empty layers are skipped.
    """
    by_layer: dict[int, list[Brick]] = {}
    for b in model.bricks:
        by_layer.setdefault(b.z, []).append(b)

    pad = cell_px // 2
    img_w = model.size_x * cell_px + pad * 2
    img_h = model.size_y * cell_px + pad * 2

    out: list[tuple[int, bytes]] = []
    for z in sorted(by_layer.keys()):
        img = Image.new("RGB", (img_w, img_h), (245, 245, 248))
        draw = ImageDraw.Draw(img)

        for gx in range(model.size_x + 1):
            x = pad + gx * cell_px
            draw.line([(x, pad), (x, pad + model.size_y * cell_px)], fill=(225, 225, 230))
        for gy in range(model.size_y + 1):
            y = pad + gy * cell_px
            draw.line([(pad, y), (pad + model.size_x * cell_px, y)], fill=(225, 225, 230))

        for b in by_layer[z]:
            r, g, bl = LEGO_PALETTE[b.color_idx][2]
            x0 = pad + b.x * cell_px
            y0 = pad + b.y * cell_px
            x1 = x0 + b.w * cell_px
            y1 = y0 + b.d * cell_px
            draw.rectangle([x0, y0, x1, y1], fill=(r, g, bl), outline=(20, 20, 25), width=2)
            stud_r = max(2, cell_px // 5)
            for sx in range(b.w):
                for sy in range(b.d):
                    cx = x0 + sx * cell_px + cell_px // 2
                    cy = y0 + sy * cell_px + cell_px // 2
                    draw.ellipse(
                        [cx - stud_r, cy - stud_r, cx + stud_r, cy + stud_r],
                        outline=(20, 20, 25), width=1,
                    )

        label = f"Layer {z + 1} / {model.size_z}"
        draw.text((pad, 4), label, fill=(40, 40, 50))

        buf = io.BytesIO()
        img.save(buf, format="PNG", optimize=True)
        out.append((z, buf.getvalue()))

    return out
