"""Export a packed brick Model to LDraw .ldr text."""
from __future__ import annotations
from .voxelize import Model
from .colors import palette_ldraw_code

# LDraw part numbers for common bricks (width x depth in studs).
# Orientation is: stud axis = -Y (LDraw is Y-down).
BRICK_PART: dict[tuple[int, int], str] = {
    (1, 1): "3005.dat",
    (1, 2): "3004.dat",
    (2, 1): "3004.dat",
    (1, 3): "3622.dat",
    (3, 1): "3622.dat",
    (1, 4): "3010.dat",
    (4, 1): "3010.dat",
    (2, 2): "3003.dat",
    (2, 3): "3002.dat",
    (3, 2): "3002.dat",
    (2, 4): "3001.dat",
    (4, 2): "3001.dat",
}

# LDraw units: 1 stud = 20 LDU in XZ, 1 brick tall = 24 LDU in Y. Y axis points DOWN.
LDU_PER_STUD = 20
LDU_PER_BRICK_H = 24


def model_to_ldraw(model: Model, name: str = "LegoVoxel") -> str:
    lines: list[str] = [
        f"0 {name}",
        f"0 Name: {name}.ldr",
        "0 Author: lego-voxelizer",
        "0 !LDRAW_ORG Model",
        "",
    ]

    for b in model.bricks:
        part = BRICK_PART.get((b.w, b.d))
        if part is None:
            continue

        # Center the model horizontally around origin.
        cx = (b.x + b.w / 2.0) - model.size_x / 2.0
        cy = (b.y + b.d / 2.0) - model.size_y / 2.0
        # LDraw Y axis points down, so stacking upward = decreasing Y.
        # Place the bottom of layer 0 at y=0, so layer z sits at y = -(z+1)*LDU_PER_BRICK_H
        # plus LDU_PER_BRICK_H/2 to put the brick origin (top-center) correctly... LDraw brick
        # origin is at the top-center of the stud base; using -(z+1)*H works for stacking.
        x_ldu = cx * LDU_PER_STUD
        y_ldu = -(b.z + 1) * LDU_PER_BRICK_H
        z_ldu = cy * LDU_PER_STUD

        # Rotation: 2x4 vs 4x2 uses same part 3001, rotated 90° around Y.
        w, d = b.w, b.d
        if w >= d:
            # identity rotation
            a, b_, c = 1, 0, 0
            d_, e, f = 0, 1, 0
            g, h, i = 0, 0, 1
        else:
            # 90° rotation around Y axis
            a, b_, c = 0, 0, 1
            d_, e, f = 0, 1, 0
            g, h, i = -1, 0, 0

        color = palette_ldraw_code(b.color_idx)
        part = BRICK_PART[(w, d)]
        lines.append(
            f"1 {color} {x_ldu:.3f} {y_ldu:.3f} {z_ldu:.3f} "
            f"{a} {b_} {c} {d_} {e} {f} {g} {h} {i} {part}"
        )

    lines.append("0")
    return "\n".join(lines)
