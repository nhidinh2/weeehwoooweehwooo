"""Vendored slice of AvaLovelace1/BrickGPT mesh2brick (MIT). See LICENSE.mesh2brick.

Modifications vs. upstream:
- Stripped open3d-based mesh frontend; we feed a binary occupancy grid directly.
- Made Gurobi (gurobipy) optional. The connectivity-rebuild pass runs without it;
  the stability-rebuild pass is silently skipped when Gurobi is unavailable.
"""
from .voxel2brick import voxel2brick
from .brick_structure import Brick

__all__ = ["voxel2brick", "Brick"]
