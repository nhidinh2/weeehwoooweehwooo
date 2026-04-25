"""Character image preprocessing: background removal + square-pad."""
from __future__ import annotations
import io
from PIL import Image


def _lazy_rembg():
    # rembg loads an ONNX model on first import; do it lazily so server startup is fast.
    from rembg import remove  # type: ignore
    return remove


def remove_background(image_bytes: bytes) -> bytes:
    """Return RGBA PNG bytes with the background cut out."""
    remove = _lazy_rembg()
    out = remove(image_bytes)  # returns PNG bytes
    return out


def square_pad(image_bytes: bytes, size: int = 1024) -> bytes:
    """Square-pad to `size`x`size` with transparent background, keep aspect."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGBA")
    w, h = img.size
    scale = size / max(w, h)
    new_w, new_h = int(w * scale), int(h * scale)
    img = img.resize((new_w, new_h), Image.LANCZOS)

    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    canvas.paste(img, ((size - new_w) // 2, (size - new_h) // 2), img)

    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()


def prepare_character_image(image_bytes: bytes, skip_rembg: bool = False) -> bytes:
    """Full prep: remove bg (optional) + square-pad to 1024."""
    if not skip_rembg:
        try:
            image_bytes = remove_background(image_bytes)
        except Exception:
            # rembg model download can fail offline; fall back to raw image.
            pass
    return square_pad(image_bytes, 1024)
