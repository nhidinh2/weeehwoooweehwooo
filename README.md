# LEGO Voxelizer

Turn any 3D model — or a single character image — into a LEGO brick build. Preview in the browser, download as `.ldr` for LEGO Studio / LeoCAD.

**Two input modes:**
1. **3D model** (`.glb`, `.obj`, `.stl`, `.ply`) — voxelizes directly.
2. **Image (AI)** — sends the image to **Hunyuan3D** via Replicate, returns a `.glb`, then voxelizes. Requires `REPLICATE_API_TOKEN`.

## Pipeline

```
mesh → normalize & orient → voxelize (anisotropic 8×8×9.6 mm) → sample mesh colors
     → snap to LEGO palette → greedy per-layer brick packing → LDraw export
```

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Only needed for the "Upload image (AI)" tab:
export REPLICATE_API_TOKEN=r8_xxx   # https://replicate.com/account/api-tokens
# Optional: override the hosted Hunyuan3D model/version:
# export REPLICATE_MODEL_VERSION=7c0bbd62ae231320ba0a01b99ef431b295426cf949fb5ffe4f4c83ad5bdaf136

uvicorn app.main:app --reload
```

Open http://localhost:8000.

## Try it

- Pick any `.glb` or `.stl` file.
- Set target height in studs (default 40).
- Use **Brick count / detail** to trade off fewer bricks vs. more detail.
- Click **Convert to LEGO**.
- Orbit the preview; download the `.ldr` and open it in [BrickLink Studio](https://www.bricklink.com/v3/studio/download.page) or [LeoCAD](https://www.leocad.org/).

## Project layout

```
app/
  main.py        # FastAPI routes (/api/convert, /api/generate-and-convert)
  voxelize.py    # mesh → voxels → packed bricks
  colors.py      # LEGO palette + nearest-color match
  ldraw.py       # LDraw .ldr export
  generate.py    # Replicate / Hunyuan3D client (image → .glb)
  preprocess.py  # rembg background removal + square pad
static/
  index.html     # three.js viewer + upload form + mode tabs
```

## Known limitations (roadmap)

- **Stability:** layer seams are not yet staggered, so tall models can shear. `_stagger_seams()` computes a score; a reroll pass is the next step.
- **Overhangs:** floating voxels aren't detected. Add support-fill or warn the user.
- **Brick packing** is greedy largest-first per layer. An ILP (ortools) or beam search would reduce 1×1 usage.
- **Color sampling** uses nearest-point-on-mesh. UV-textured GLBs work via vertex color if baked; otherwise you get per-triangle flat color.
- **Instructions:** LDraw export has no step ordering. Import into Studio to generate steps automatically.
