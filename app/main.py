"""FastAPI entrypoint: upload a mesh, return LEGO brick JSON + LDraw text."""
from __future__ import annotations
import io
import os
import time
import zipfile
from collections import Counter

from dotenv import load_dotenv

load_dotenv()  # picks up REPLICATE_API_TOKEN etc. from a gitignored .env

import trimesh
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles

from .colors import LEGO_PALETTE, palette_name
from .generate import GenerationError, image_to_glb
from .ldraw import model_to_ldraw
from .preprocess import prepare_character_image
from .voxelize import pack_bricks, pack_bricks_brickgpt, render_layer_images, voxelize_mesh

PACKERS = {"greedy": pack_bricks, "brickgpt": pack_bricks_brickgpt}


def _resolve_packer(packer: str):
    fn = PACKERS.get(packer)
    if fn is None:
        raise HTTPException(400, f"Unknown packer '{packer}'. Use one of: {sorted(PACKERS)}")
    return fn

app = FastAPI(title="LEGO Voxelizer")

STATIC_DIR = os.path.join(os.path.dirname(__file__), "..", "static")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/output", StaticFiles(directory=OUTPUT_DIR), name="output")


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    with open(os.path.join(STATIC_DIR, "index.html"), "r") as f:
        return HTMLResponse(f.read())


def _conversion_options(
    rotate_x: int,
    rotate_y: int,
    rotate_z: int,
    forced_color_idx: int,
) -> dict:
    rotations = (rotate_x, rotate_y, rotate_z)
    if any(r < 0 or r >= 360 or r % 10 != 0 for r in rotations):
        raise HTTPException(400, "Rotation must be a multiple of 10 in [0, 350]")
    if forced_color_idx < -1 or forced_color_idx >= len(LEGO_PALETTE):
        raise HTTPException(400, "Invalid LEGO color selection")
    return {
        "rotate_x": rotate_x,
        "rotate_y": rotate_y,
        "rotate_z": rotate_z,
        "forced_color_idx": None if forced_color_idx == -1 else forced_color_idx,
    }


def _effective_target_studs(target_studs: int, detail_scale: float) -> int:
    if detail_scale not in (0.5, 1.0, 1.5):
        raise HTTPException(400, "Detail scale must be 0.5, 1.0, or 1.5")
    effective = round(target_studs * detail_scale)
    return max(4, min(120, effective))


@app.post("/api/convert")
async def convert(
    file: UploadFile = File(...),
    target_studs: int = Form(40),
    hollow: bool = Form(False),
    rotate_x: int = Form(0),
    rotate_y: int = Form(0),
    rotate_z: int = Form(0),
    forced_color_idx: int = Form(-1),
    detail_scale: float = Form(1.0),
    packer: str = Form("greedy"),
) -> JSONResponse:
    if target_studs < 4 or target_studs > 120:
        raise HTTPException(400, "target_studs must be between 4 and 120")
    options = _conversion_options(rotate_x, rotate_y, rotate_z, forced_color_idx)
    effective_target_studs = _effective_target_studs(target_studs, detail_scale)
    pack_fn = _resolve_packer(packer)

    data = await file.read()
    suffix = os.path.splitext(file.filename or "")[1].lower().lstrip(".") or "glb"
    try:
        loaded = trimesh.load(io.BytesIO(data), file_type=suffix, force="mesh")
    except Exception as exc:
        raise HTTPException(400, f"Could not parse mesh: {exc}") from exc

    if not isinstance(loaded, trimesh.Trimesh) or len(loaded.faces) == 0:
        raise HTTPException(400, "Uploaded file has no usable mesh geometry")

    occ, color_grid = voxelize_mesh(
        loaded,
        target_studs=effective_target_studs,
        hollow=hollow,
        **options,
    )
    if not occ.any():
        raise HTTPException(400, "Voxelization produced no filled cells")

    model = pack_fn(color_grid)
    return JSONResponse(_model_to_payload(model))


@app.post("/api/generate-and-convert")
async def generate_and_convert(
    file: UploadFile = File(...),
    target_studs: int = Form(40),
    hollow: bool = Form(False),
    skip_rembg: bool = Form(False),
    rotate_x: int = Form(0),
    rotate_y: int = Form(0),
    rotate_z: int = Form(0),
    forced_color_idx: int = Form(-1),
    detail_scale: float = Form(1.0),
    packer: str = Form("greedy"),
) -> JSONResponse:
    """Image -> Hunyuan3D .glb -> LEGO bricks in one shot."""
    if target_studs < 4 or target_studs > 120:
        raise HTTPException(400, "target_studs must be between 4 and 120")
    options = _conversion_options(rotate_x, rotate_y, rotate_z, forced_color_idx)
    effective_target_studs = _effective_target_studs(target_studs, detail_scale)
    pack_fn = _resolve_packer(packer)

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(400, "Empty image upload")

    prepped = prepare_character_image(image_bytes, skip_rembg=skip_rembg)

    try:
        glb_bytes = await image_to_glb(prepped, mime="image/png")
    except GenerationError as exc:
        raise HTTPException(502, str(exc)) from exc

    glb_filename = f"hunyuan_{int(time.time())}.glb"
    glb_path = os.path.join(OUTPUT_DIR, glb_filename)
    with open(glb_path, "wb") as f:
        f.write(glb_bytes)
    glb_url = f"/output/{glb_filename}"

    try:
        loaded = trimesh.load(io.BytesIO(glb_bytes), file_type="glb", force="mesh")
    except Exception as exc:
        raise HTTPException(500, f"Generated mesh unparseable: {exc}") from exc

    if not isinstance(loaded, trimesh.Trimesh) or len(loaded.faces) == 0:
        raise HTTPException(500, "Generated mesh has no geometry")

    occ, color_grid = voxelize_mesh(
        loaded,
        target_studs=effective_target_studs,
        hollow=hollow,
        **options,
    )
    if not occ.any():
        raise HTTPException(500, "Voxelization produced no filled cells")

    model = pack_fn(color_grid)
    payload = _model_to_payload(model)
    payload["generated_glb_url"] = glb_url
    return JSONResponse(payload)


def _model_to_payload(model) -> dict:
    parts: Counter[tuple[int, int, int]] = Counter()
    bricks_json: list[dict] = []
    for b in model.bricks:
        parts[(b.w, b.d, b.color_idx)] += 1
        r, g, blu = LEGO_PALETTE[b.color_idx][2]
        bricks_json.append({
            "x": b.x, "y": b.y, "z": b.z,
            "w": b.w, "d": b.d,
            "r": r, "g": g, "b": blu,
            "color": palette_name(b.color_idx),
        })
    parts_json = [
        {"w": w, "d": d, "color": palette_name(c), "count": n}
        for (w, d, c), n in sorted(parts.items(), key=lambda kv: -kv[1])
    ]
    return {
        "size": [model.size_x, model.size_y, model.size_z],
        "brick_count": len(model.bricks),
        "bricks": bricks_json,
        "parts_list": parts_json,
        "ldraw": model_to_ldraw(model),
    }


@app.post("/api/layer-images")
async def layer_images(
    file: UploadFile = File(...),
    target_studs: int = Form(40),
    hollow: bool = Form(False),
    rotate_x: int = Form(0),
    rotate_y: int = Form(0),
    rotate_z: int = Form(0),
    forced_color_idx: int = Form(-1),
    detail_scale: float = Form(1.0),
    packer: str = Form("greedy"),
) -> Response:
    """Re-run the pipeline and return one PNG per non-empty Z-layer, zipped."""
    if target_studs < 4 or target_studs > 120:
        raise HTTPException(400, "target_studs must be between 4 and 120")
    options = _conversion_options(rotate_x, rotate_y, rotate_z, forced_color_idx)
    effective_target_studs = _effective_target_studs(target_studs, detail_scale)
    pack_fn = _resolve_packer(packer)

    data = await file.read()
    suffix = os.path.splitext(file.filename or "")[1].lower().lstrip(".") or "glb"
    try:
        loaded = trimesh.load(io.BytesIO(data), file_type=suffix, force="mesh")
    except Exception as exc:
        raise HTTPException(400, f"Could not parse mesh: {exc}") from exc

    if not isinstance(loaded, trimesh.Trimesh) or len(loaded.faces) == 0:
        raise HTTPException(400, "Uploaded file has no usable mesh geometry")

    occ, color_grid = voxelize_mesh(
        loaded,
        target_studs=effective_target_studs,
        hollow=hollow,
        **options,
    )
    if not occ.any():
        raise HTTPException(400, "Voxelization produced no filled cells")

    model = pack_fn(color_grid)
    layers = render_layer_images(model)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        width = max(2, len(str(model.size_z)))
        for z, png in layers:
            zf.writestr(f"layer_{z + 1:0{width}d}.png", png)

    return Response(
        content=buf.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="lego-layers.zip"'},
    )


@app.get("/healthz", response_class=PlainTextResponse)
def healthz() -> str:
    return "ok"
