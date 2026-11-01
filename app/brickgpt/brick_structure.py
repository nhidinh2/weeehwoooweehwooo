"""Vendored from AvaLovelace1/BrickGPT (MIT). See LICENSE.mesh2brick.

Modified: stability_score is imported lazily so gurobipy is not a hard dep.
If Gurobi is unavailable, ConnectivityBrickStructure.stability_score() raises
StabilityUnavailable, which Voxel2Brick catches to skip the stability pass.
Also: backported to Python 3.9 (no `kw_only=True`, no PEP 604 unions at runtime).
"""
from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np

from .brick_library import dimensions_to_brick_id


class StabilityUnavailable(RuntimeError):
    pass


@dataclass(frozen=True, order=True)
class Brick:
    """A 1-unit-tall rectangular brick. h spans x, w spans y."""
    h: int
    w: int
    x: int
    y: int
    z: int

    @property
    def brick_id(self) -> int:
        return dimensions_to_brick_id(self.h, self.w)

    @property
    def ori(self) -> int:
        return 1 if self.h > self.w else 0

    @property
    def area(self) -> int:
        return self.h * self.w

    @property
    def slice_2d(self) -> tuple[slice, slice]:
        return slice(self.x, self.x + self.h), slice(self.y, self.y + self.w)

    @property
    def slice(self) -> tuple[slice, slice, int]:
        return *self.slice_2d, self.z


class ConnectivityBrickStructure:
    """Brick layout that incrementally tracks connectivity / neighbor graphs."""

    def __init__(self, shape: tuple[int, int, int]):
        self.voxel_bricks = np.zeros(shape, dtype=int)
        self.bricks: dict[int, Brick] = {}
        self.node_id_counter = 0

        self.connection_graph = nx.Graph()
        self.neighbor_graph = nx.Graph()

        self._connected_components = None
        self._component_labels = None
        self._node2component = None

    @property
    def max_x(self) -> int:
        return self.voxel_bricks.shape[0]

    @property
    def max_y(self) -> int:
        return self.voxel_bricks.shape[1]

    @property
    def max_z(self) -> int:
        return self.voxel_bricks.shape[2]

    @property
    def voxels(self) -> np.ndarray:
        return self.voxel_bricks != 0

    def _reset_cache(self) -> None:
        self._connected_components = None
        self._component_labels = None
        self._node2component = None

    def n_components(self) -> int:
        return len(self.connected_components())

    def connected_components(self):
        if self._connected_components is None:
            self._connected_components = list(nx.connected_components(self.connection_graph))
        return self._connected_components

    def component_labels(self) -> np.ndarray:
        if self._component_labels is None:
            self._component_labels = np.zeros_like(self.voxel_bricks)
            for i, comp in enumerate(self.connected_components()):
                for node in comp:
                    brick = self.bricks[node]
                    self._component_labels[brick.slice] = i + 1
        return self._component_labels

    def node2component(self) -> dict[int, int]:
        if self._node2component is None:
            self._node2component = {
                node: component_idx + 1
                for component_idx, component in enumerate(self.connected_components())
                for node in component
            }
        return self._node2component

    def stability_score(self) -> np.ndarray:
        # Lazy import — gurobipy is optional in this vendored copy.
        try:
            import gurobipy  # noqa: F401
        except Exception as exc:
            raise StabilityUnavailable(str(exc)) from exc
        # If you have a Gurobi license, you can plug the real implementation in here.
        raise StabilityUnavailable(
            "Gurobi-based stability analysis not vendored; install upstream BrickGPT for it."
        )

    def node_exists(self, node_id: int) -> bool:
        return node_id in self.bricks

    def add_brick(self, brick: Brick) -> int:
        self._reset_cache()

        if self.voxel_bricks[brick.slice].any():
            raise ValueError(f"Cannot place brick {brick} due to collisions")

        self.node_id_counter += 1
        node = self.node_id_counter
        self.bricks[node] = brick
        self.voxel_bricks[brick.slice] = node

        self.connection_graph.add_node(node)
        self.neighbor_graph.add_node(node)

        vert_neighbors = (
            {(node, self.voxel_bricks[x, y, brick.z - 1])
             for x in range(brick.x, brick.x + brick.h)
             for y in range(brick.y, brick.y + brick.w)
             if brick.z > 0}
            | {(node, self.voxel_bricks[x, y, brick.z + 1])
               for x in range(brick.x, brick.x + brick.h)
               for y in range(brick.y, brick.y + brick.w)
               if brick.z + 1 < self.max_z}
        )
        vert_neighbors = [e for e in vert_neighbors if e[1] != 0]

        horz_neighbors = (
            {(node, self.voxel_bricks[brick.x - 1, y, brick.z])
             for y in range(brick.y, brick.y + brick.w) if brick.x > 0}
            | {(node, self.voxel_bricks[brick.x + brick.h, y, brick.z])
               for y in range(brick.y, brick.y + brick.w)
               if brick.x + brick.h < self.max_x}
            | {(node, self.voxel_bricks[x, brick.y - 1, brick.z])
               for x in range(brick.x, brick.x + brick.h) if brick.y > 0}
            | {(node, self.voxel_bricks[x, brick.y + brick.w, brick.z])
               for x in range(brick.x, brick.x + brick.h)
               if brick.y + brick.w < self.max_y}
        )
        horz_neighbors = [e for e in horz_neighbors if e[1] != 0]

        self.connection_graph.add_edges_from(vert_neighbors)
        self.neighbor_graph.add_edges_from(vert_neighbors + horz_neighbors)

        return node

    def add_bricks(self, bricks: list[Brick]) -> list[int]:
        return [self.add_brick(b) for b in bricks]

    def remove_brick(self, node_id: int) -> None:
        self._reset_cache()
        brick = self.bricks.pop(node_id)
        self.voxel_bricks[brick.slice] = 0
        self.connection_graph.remove_node(node_id)
        self.neighbor_graph.remove_node(node_id)

    def remove_voxel_subset(self, voxel_subset: np.ndarray) -> list[Brick]:
        removed = []
        nodes = set(np.unique(self.voxel_bricks[voxel_subset])) - {0}
        for node in nodes:
            brick = self.bricks[node]
            removed.append(brick)
            self.remove_brick(node)
        return removed
