# Image-to-LEGO

Turn a single character image, or any 3D model, into a buildable LEGO model. An image-to-3D model (Hunyuan3D) generates the mesh. The pipeline voxelizes it on LEGO's real brick grid, matches colors to the LEGO palette, and packs the voxels into bricks. You can preview the build in the browser and download it as an LDraw `.ldr` file for BrickLink Studio or LeoCAD.

<p align="center">
  <img src="docs/bricks.png" width="420" alt="A generated character rebuilt from 2,797 LEGO bricks">
</p>

![The app: upload panel, packer and color options, parts list, and the three.js preview](docs/app.png)

*A Hunyuan3D-generated character at 40 studs tall: 2,797 bricks in 64 size/color combinations, converted in about 2.6 s on a laptop (Apple Silicon).*

## Pipeline

```
image ─► background removal (rembg) ─► Hunyuan3D via Replicate ─► .glb mesh
                                                                    │
3D model (.glb .obj .stl .ply) ─────────────────────────────────────┤
                                                                    ▼
normalize & orient ─► voxelize on an anisotropic 8 × 8 × 9.6 mm grid (one brick cell)
                  ─► sample colors (UV texture, vertex colors, or per-face)
                  ─► snap to the LEGO palette
                  ─► pack bricks layer by layer ─► LDraw .ldr + parts list + layer images
```

### Brick packing

There are two packers. You pick one in the UI (`packer` on the API).

| Packer | How it works | Sample model (40 studs) |
| --- | --- | --- |
| **Greedy** (default) | Per Z-layer, it places the largest same-colored brick that fits. When two placements tie, it picks the one whose vertical edges line up with fewer seams in the layer below, so joints get staggered. | 2,797 bricks, ~2.6 s |
| **BrickGPT** | Uses the connectivity-aware `mesh2brick` packer from [BrickGPT](https://github.com/AvaLovelace1/BrickGPT) (MIT, included in `app/brickgpt/`). It works on plain occupancy (filled or empty cells), and colors are added back afterward. | 2,062 bricks, ~4.6 s |

Greedy keeps color regions sharp. BrickGPT uses about 26% fewer bricks and gives sturdier builds, but colors come out blockier.

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Only needed for the "Upload image (AI)" tab:
export REPLICATE_API_TOKEN=r8_xxx   # https://replicate.com/account/api-tokens
# Optional: override the hosted Hunyuan3D model/version:
# export REPLICATE_MODEL_VERSION=<version-hash>

uvicorn app.main:app --reload
```

Open http://localhost:8000.

1. Choose **Upload 3D model** (`.glb`, `.obj`, `.stl`, `.ply`) or **Upload image (AI)**.
2. Set the target height in studs, the detail level, the packer, the rotation, and the color mode.
3. Click **Convert to LEGO**. Drag to orbit the preview.
4. Download the `.ldr` file, or a zip of per-layer build images.

## API

| Route | Purpose |
| --- | --- |
| `POST /api/convert` | Mesh upload → bricks, parts list, and LDraw text |
| `POST /api/generate-and-convert` | Image upload → Hunyuan3D → bricks |
| `POST /api/layer-images` | Layer-by-layer PNG build guide (zip) |
| `GET /healthz` | Health check |

## Project layout

```
app/
  main.py        # FastAPI routes
  voxelize.py    # mesh → voxels → colors → greedy seam-aware packing
  brickgpt/      # BrickGPT mesh2brick packer (MIT, see LICENSE.mesh2brick)
  colors.py      # LEGO palette + nearest-color match
  ldraw.py       # LDraw .ldr export
  generate.py    # Replicate / Hunyuan3D client (image → .glb)
  preprocess.py  # rembg background removal + square pad
static/
  index.html     # three.js viewer, upload form, and controls
```

## Open problems

- **Stability:** the greedy packer only tries to stagger seams when choosing between equal-sized bricks. A physics or connectivity check (like BrickGPT's) followed by a local reroll would make the color-preserving packer stable too.
- **Overhangs:** nothing detects floating voxels yet. The next step is to add support bricks or warn the user.
- **Packing quality:** greedy placement uses too many 1×1 bricks. An ILP or beam search could cut the brick count while keeping color boundaries.
- **Instructions:** the LDraw export has no step order. Layer images help for now; importing into Studio can generate real build steps.
- **Agentic generation:** a natural next step is a text-to-build agent that calls generation → voxelize → check stability as tools, and retries until the model is buildable.
