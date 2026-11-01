"""Vendored from AvaLovelace1/BrickGPT (MIT). See LICENSE.mesh2brick.

Modified: stability-rebuild pass is wrapped in try/except StabilityUnavailable so
the packer runs without Gurobi (only the connectivity-rebuild pass — which is
what fixes the layer-shearing problem — runs in that case). Backported to
Python 3.9 (PEP 604 unions live behind `from __future__ import annotations`).
"""
from __future__ import annotations

from queue import PriorityQueue
from typing import Callable

import networkx as nx
import numpy as np

from .brick_library import brick_library, dimensions_to_brick_id
from .brick_structure import Brick, ConnectivityBrickStructure, StabilityUnavailable


def first_zero_idx(arr: np.ndarray, axis: int = -1) -> np.ndarray:
    arr_eq_zero = arr == 0
    return np.where(
        arr_eq_zero.any(axis=axis),
        np.argmax(arr_eq_zero, axis=axis),
        arr.shape[axis],
    )


def first_nonzero_idx(arr: np.ndarray, axis: int = -1) -> np.ndarray:
    return first_zero_idx(arr == 0, axis)


def k_ring_neighbors(node, k: int, graph: nx.Graph) -> list:
    return list(nx.single_source_shortest_path(graph, node, cutoff=k).keys())


def valid_brick(h, w) -> bool:
    try:
        dimensions_to_brick_id(h, w)
        return True
    except ValueError:
        return False


def get_merged_brick(b1: Brick, b2: Brick) -> Brick | None:
    assert b1.z == b2.z

    if b1.x == b2.x and b1.h == b2.h and (b1.y + b1.w == b2.y or b2.y + b2.w == b1.y):
        new_h, new_w = b1.h, b1.w + b2.w
        if valid_brick(new_h, new_w):
            return Brick(h=new_h, w=new_w, x=b1.x, y=min(b1.y, b2.y), z=b1.z)

    if b1.y == b2.y and b1.w == b2.w and (b1.x + b1.h == b2.x or b2.x + b2.h == b1.x):
        new_h, new_w = b1.h + b2.h, b1.w
        if valid_brick(new_h, new_w):
            return Brick(h=new_h, w=new_w, x=min(b1.x, b2.x), y=b1.y, z=b1.z)

    return None


class Voxel2Brick:
    def __init__(self, voxels: np.ndarray, max_failures: int = 10, seed: int = 42):
        self.voxels = voxels.astype(bool)
        self.bricks = ConnectivityBrickStructure(self.voxels.shape)

        self.n_failures = 0
        self.max_failures = max_failures
        self.rng = np.random.default_rng(seed)

    @property
    def max_x(self) -> int:
        return self.voxels.shape[0]

    @property
    def max_y(self) -> int:
        return self.voxels.shape[1]

    @property
    def max_z(self) -> int:
        return self.voxels.shape[2]

    def __call__(self) -> list[Brick]:
        # Pass 1: greedy fill
        self._brickify_voxels_greedy(self.voxels, self._greedy_priority)
        min_components_possible = nx.number_connected_components(self.bricks.neighbor_graph)

        # Pass 2: split + re-merge to reduce # connected components (fixes shearing)
        n_components = self.bricks.n_components()
        self.n_failures = 0
        while self.n_failures < self.max_failures:
            if n_components == min_components_possible:
                break
            critical_voxels = self._find_critical_voxels_connectivity()
            removed = self.bricks.remove_voxel_subset(critical_voxels)
            reverse = self.rng.uniform() > 0.5
            self._brickify_voxels_greedy(
                critical_voxels, self._component_priority, reverse_layer_order=reverse
            )
            new_n = self.bricks.n_components()
            if new_n < n_components:
                n_components = new_n
                self.n_failures = 0
            else:
                self.bricks.remove_voxel_subset(critical_voxels)
                self.bricks.add_bricks(removed)
                self.n_failures += 1

        # Pass 3: split + re-merge to improve stability — needs Gurobi.
        # If unavailable, skip silently and return what we have.
        try:
            stability = self.bricks.stability_score()
        except StabilityUnavailable:
            return list(self.bricks.bricks.values())

        n_components = self.bricks.n_components()
        self.n_failures = 0
        while self.n_failures < self.max_failures:
            if stability.max() < 1.0:
                break
            critical_voxels = self._find_critical_voxels_stability(stability)
            removed = self.bricks.remove_voxel_subset(critical_voxels)
            self._brickify_voxels_merge(critical_voxels)
            new_stability = self.bricks.stability_score()
            new_n = self.bricks.n_components()
            if new_stability.mean() < stability.mean() and new_n <= n_components:
                stability = new_stability
                n_components = new_n
                self.n_failures = 0
            else:
                self.bricks.remove_voxel_subset(critical_voxels)
                self.bricks.add_bricks(removed)
                self.n_failures += 1

        return list(self.bricks.bricks.values())

    def _brickify_voxels_greedy(
        self,
        voxel_subset: np.ndarray,
        priority: Callable,
        reverse_layer_order: bool = False,
    ) -> None:
        self._brickify_voxels(
            voxel_subset,
            lambda v, z: self._brickify_layer_greedy(v, z, priority),
            reverse_layer_order=reverse_layer_order,
        )

    def _brickify_voxels_merge(
        self, voxel_subset: np.ndarray, reverse_layer_order: bool = False
    ) -> None:
        self._brickify_voxels(
            voxel_subset, self._brickify_layer_merge, reverse_layer_order=reverse_layer_order
        )

    def _brickify_voxels(
        self,
        voxel_subset: np.ndarray,
        layer_brickify_fn: Callable,
        reverse_layer_order: bool = False,
    ) -> None:
        col_sums = voxel_subset.sum(axis=(0, 1))
        min_z = first_nonzero_idx(col_sums)
        max_z = self.max_z - first_nonzero_idx(col_sums[::-1])
        zs = range(min_z, max_z)
        if reverse_layer_order:
            zs = reversed(zs)
        for z in zs:
            layer_brickify_fn(voxel_subset, z)

    def _brickify_layer_greedy(
        self, voxel_subset: np.ndarray, z: int, priority: Callable
    ) -> None:
        brick_dimensions = (
            [(v["height"], v["width"]) for v in brick_library.values()]
            + [(v["width"], v["height"]) for v in brick_library.values()
               if v["height"] != v["width"]]
        )

        layer = voxel_subset[..., z]
        min_x = first_nonzero_idx(layer.sum(axis=1))
        max_x = self.max_x - first_nonzero_idx(layer.sum(axis=1)[::-1])
        min_y = first_nonzero_idx(layer.sum(axis=0))
        max_y = self.max_y - first_nonzero_idx(layer.sum(axis=0)[::-1])

        all_placements = [
            Brick(h=h, w=w, x=x, y=y, z=z)
            for h, w in brick_dimensions
            for x in range(min_x, max_x - h + 1)
            for y in range(min_y, max_y - w + 1)
        ]
        valid_placements = [b for b in all_placements if voxel_subset[b.slice].all()]

        for brick in sorted(valid_placements, key=priority):
            try:
                self.bricks.add_brick(brick)
            except ValueError:
                pass

    def _greedy_priority(self, brick: Brick):
        dangles = 1 if 0 < self._calc_support_ratio(brick) < 1 else 0
        shorter_side = min(brick.h, brick.w)
        ori_priority = (-1 if brick.ori == 0 else 1) * (-1) ** brick.z
        return (-dangles, -self._count_gaps(brick), -shorter_side, -brick.area,
                ori_priority, brick.x, brick.y, brick.z)

    def _component_priority(self, brick: Brick):
        return -self._count_connecting_components(brick), -brick.area, self.rng.uniform()

    def _calc_support_ratio(self, brick: Brick) -> float:
        if brick.z == 0:
            return 1.0
        total = brick.h * brick.w
        supported = self.voxels[brick.slice_2d[0], brick.slice_2d[1], brick.z - 1].sum()
        return supported / total

    def _count_gaps(self, brick: Brick) -> int:
        if brick.z == 0:
            return 0
        under = self.bricks.voxel_bricks[brick.slice_2d[0], brick.slice_2d[1], :brick.z]
        horz_gaps = under[:-1, :, :] != under[1:, :, :]
        vert_gaps = under[:, :-1, :] != under[:, 1:, :]
        horz_depths = first_zero_idx(horz_gaps[..., ::-1])
        vert_depths = first_zero_idx(vert_gaps[..., ::-1])
        return horz_depths.sum() + vert_depths.sum()

    def _count_connecting_components(self, brick: Brick) -> int:
        components: set = set()
        labels = self.bricks.component_labels()
        if brick.z > 0:
            components |= set(np.unique(labels[brick.slice_2d[0], brick.slice_2d[1], brick.z - 1])) - {0}
        if brick.z < self.max_z - 1:
            components |= set(np.unique(labels[brick.slice_2d[0], brick.slice_2d[1], brick.z + 1])) - {0}
        return len(components)

    def _brickify_layer_merge(self, voxel_subset: np.ndarray, z: int) -> None:
        voxel_idxs = list(zip(*np.nonzero(voxel_subset[..., z])))
        brick_1x1s = [Brick(h=1, w=1, x=x, y=y, z=z) for x, y in voxel_idxs]
        node_ids = [self.bricks.add_brick(b) for b in brick_1x1s]

        pq: PriorityQueue = PriorityQueue()
        for b1 in node_ids:
            self._add_mergeable_pairs_to_queue(b1, pq, voxel_subset)

        while not pq.empty():
            _, b1, b2, merged = pq.get()
            if not self.bricks.node_exists(b1) or not self.bricks.node_exists(b2):
                continue
            self.bricks.remove_brick(b1)
            self.bricks.remove_brick(b2)
            b3 = self.bricks.add_brick(merged)
            self._add_mergeable_pairs_to_queue(b3, pq, voxel_subset)

    def _add_mergeable_pairs_to_queue(
        self, b1: int, pq: PriorityQueue, voxel_subset: np.ndarray
    ) -> None:
        for b2 in self.bricks.neighbor_graph.neighbors(b1):
            brick1, brick2 = self.bricks.bricks[b1], self.bricks.bricks[b2]
            if brick2.z != brick1.z or not voxel_subset[brick2.slice].all():
                continue
            merged = get_merged_brick(brick1, brick2)
            if merged:
                pq.put((self.rng.uniform(0, 1), b1, b2, merged))

    def _find_critical_voxels_connectivity(self) -> np.ndarray:
        nodes = list(self.bricks.bricks.keys())
        pvals = np.array(
            [self._num_neighboring_components(node) - 1 for node in nodes],
            dtype=float,
        )
        if pvals.sum() == 0:
            return np.zeros_like(self.voxels)
        pvals /= pvals.sum()
        weakest = nodes[int(np.argmax(self.rng.multinomial(1, pvals)))]
        return self._get_critical_voxels(weakest)

    def _num_neighboring_components(self, node: int) -> int:
        n2c = self.bricks.node2component()
        components = ({n2c[n] for n in self.bricks.neighbor_graph.neighbors(node)}
                      | {n2c[node]})
        return len(components)

    def _find_critical_voxels_stability(self, stability: np.ndarray) -> np.ndarray:
        if stability.max() < 1.0:
            return np.zeros_like(self.voxels)
        weakest_idx = np.unravel_index(int(np.argmax(stability)), stability.shape)
        weakest = self.bricks.voxel_bricks[weakest_idx]
        return self._get_critical_voxels(weakest)

    def _get_critical_voxels(self, critical_node) -> np.ndarray:
        nodes = k_ring_neighbors(critical_node, self._k_ring_size(), self.bricks.neighbor_graph)
        out = np.zeros_like(self.voxels)
        for n in nodes:
            out[self.bricks.bricks[n].slice] = 1
        return out

    def _k_ring_size(self) -> int:
        return self.n_failures // 10 + 1


def voxel2brick(voxels: np.ndarray, **kwargs) -> list[Brick]:
    """Run the BrickGPT mesh2brick packer on a binary occupancy grid (X, Y, Z).

    Returns a flat list of Brick (each 1 unit tall, with x/y/z/h/w in voxel units).
    """
    return Voxel2Brick(voxels, **kwargs)()
