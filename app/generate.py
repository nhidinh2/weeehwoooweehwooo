"""Image -> 3D mesh via Replicate's Hunyuan3D endpoint."""
from __future__ import annotations
import asyncio
import base64
import io
import os
import time

import httpx

# Hunyuan3D-2 on Hugging Face is a downloadable/local model, not a hosted
# inference endpoint. This app uses Replicate for hosted image -> mesh runs.
DEFAULT_MODEL = os.getenv(
    "REPLICATE_MODEL",
    "ndreca/hunyuan3d-2.1",
)
DEFAULT_VERSION = os.getenv(
    "REPLICATE_MODEL_VERSION",
    "7c0bbd62ae231320ba0a01b99ef431b295426cf949fb5ffe4f4c83ad5bdaf136",
)

REPLICATE_API = "https://api.replicate.com/v1"
POLL_INTERVAL_S = 2.0
MAX_WAIT_S = float(os.getenv("REPLICATE_MAX_WAIT_S", "600"))


class GenerationError(RuntimeError):
    pass


def _token() -> str:
    t = os.getenv("REPLICATE_API_TOKEN")
    if not t:
        raise GenerationError(
            "REPLICATE_API_TOKEN env var is not set. "
            "Get one at https://replicate.com/account/api-tokens"
        )
    return t


def _image_to_data_url(image_bytes: bytes, mime: str = "image/png") -> str:
    b64 = base64.b64encode(image_bytes).decode("ascii")
    return f"data:{mime};base64,{b64}"


async def image_to_glb(image_bytes: bytes, mime: str = "image/png") -> bytes:
    """Send a (preferably background-removed) image to Hunyuan3D, return .glb bytes."""
    token = _token()
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }
    data_url = _image_to_data_url(image_bytes, mime)

    input_payload = {
        "image": data_url,
        "remove_background": False,  # we already did it
        "generate_texture": True,
    }
    if DEFAULT_VERSION:
        create_url = f"{REPLICATE_API}/predictions"
        payload = {
            "version": DEFAULT_VERSION,
            "input": input_payload,
        }
    else:
        create_url = f"{REPLICATE_API}/models/{DEFAULT_MODEL}/predictions"
        payload = {
            "input": input_payload,
        }

    async with httpx.AsyncClient(timeout=30.0) as client:
        r = await client.post(create_url, headers=headers, json=payload)
        if r.status_code >= 400:
            raise GenerationError(
                f"Replicate create failed at {create_url}: {r.status_code} {r.text}"
            )
        pred = r.json()
        get_url = pred["urls"]["get"]
        cancel_url = pred["urls"].get("cancel")

        start = time.time()
        while True:
            elapsed = time.time() - start
            if elapsed > MAX_WAIT_S:
                if cancel_url:
                    try:
                        await client.post(cancel_url, headers=headers, timeout=10.0)
                    except Exception:
                        pass
                raise GenerationError(
                    f"Hunyuan generation timed out after {int(elapsed)}s "
                    f"(MAX_WAIT_S={int(MAX_WAIT_S)}). Set REPLICATE_MAX_WAIT_S to wait longer."
                )
            await asyncio.sleep(POLL_INTERVAL_S)
            r = await client.get(get_url, headers=headers)
            r.raise_for_status()
            pred = r.json()
            status = pred.get("status")
            if status == "succeeded":
                break
            if status in ("failed", "canceled"):
                raise GenerationError(
                    f"Hunyuan generation {status}: {pred.get('error')}"
                )

        output = pred.get("output")
        glb_url = _extract_glb_url(output)
        if not glb_url:
            raise GenerationError(f"No .glb found in Replicate output: {output!r}")

        r = await client.get(glb_url, timeout=60.0)
        r.raise_for_status()
        return r.content


def _extract_glb_url(output) -> str | None:
    """Replicate outputs vary by model: sometimes a string, list, or dict."""
    if output is None:
        return None
    if isinstance(output, str):
        return output if output.endswith((".glb", ".gltf")) else output
    if isinstance(output, list):
        for item in output:
            url = _extract_glb_url(item)
            if url:
                return url
        return None
    if isinstance(output, dict):
        # common keys seen across Hunyuan variants
        for key in ("mesh", "glb", "textured_mesh", "output", "model"):
            if key in output:
                url = _extract_glb_url(output[key])
                if url:
                    return url
    return None
