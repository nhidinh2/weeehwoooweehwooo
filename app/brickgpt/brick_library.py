"""Vendored from AvaLovelace1/BrickGPT (MIT). See LICENSE.mesh2brick."""
from __future__ import annotations

import json
from pathlib import Path

with open(Path(__file__).parent / "brick_library.json") as f:
    brick_library = json.load(f)

max_brick_dimension = max(
    max(props["height"], props["width"]) for props in brick_library.values()
)


def _make_dimensions_to_brick_id_dict() -> dict:
    result = {}
    for brick_id, props in brick_library.items():
        key = (props["height"], props["width"])
        if key not in result:
            result[key] = int(brick_id)
    return result


_dimensions_to_brick_id_dict = _make_dimensions_to_brick_id_dict()


def dimensions_to_brick_id(h: int, w: int) -> int:
    if h > w:
        h, w = w, h
    try:
        return _dimensions_to_brick_id_dict[(h, w)]
    except KeyError:
        raise ValueError(f"No brick ID for brick of dimensions: {h}x{w}")


def brick_id_to_dimensions(brick_id: int) -> tuple[int, int]:
    return brick_library[str(brick_id)]["height"], brick_library[str(brick_id)]["width"]


def brick_id_to_part_id(brick_id: int) -> str:
    return brick_library[str(brick_id)]["partID"]
