"""
TPUGraph: loads a TPUGraphs npz file and infers shapes, types, and slice halves.

Shapes are (128, 128), or (1, 128) / (128, 256) / (1, 1) at broadcast, slice and index nodes.
Types are extracted per-node from node_feat one-hot encoding (columns 2-20).
"""

import numpy as np
from collections import deque, defaultdict

TILE = 128

# node_feat columns 2-20 are one-hot encoding of shape_element_type
SUPPORTED_TYPES = {
    3: "pred",
    4: "s8",
    5: "s16",
    6: "s32",
    7: "s64",
    8: "u8",
    9: "u16",
    10: "u32",
    11: "u64",
    12: "f16",
    13: "f32",
    14: "f64",
    15: "f32",  # bf16 uplifted to f32
    18: "tuple",
}


class TPUGraph:
    """
    TPUGraphs computation graph with all derived annotations.

    Attributes:
        producers: dict[int, list[int]] -- node -> list of producer node ids
        nodes: list[int]           -- opcode per node index
        order: list[int]           -- topological order (inputs first)
        types: dict[int, str]      -- per-node HLO element type (e.g. "f32", "pred")
        shapes: dict[int, tuple]   -- per-node tensor shape (e.g. (128, 128))
        slice_halves: dict[int, int] -- for slice nodes: 0 = first half, 1 = second half
    """

    def __init__(self, data_path: str):
        """Load graph from npz file, filtering out fusion nodes (opcode 41)."""
        d = dict(np.load(data_path))
        raw_nodes = d['node_opcode']
        edges = d['edge_index']
        node_feat = d['node_feat']

        # edge_index rows are (consumer, producer)
        self.producers = defaultdict(list)
        for edge in edges:
            src, dst = int(edge[0]), int(edge[1])
            if raw_nodes[src] != 41 and raw_nodes[dst] != 41:
                self.producers[src].append(dst)

        self.nodes = [int(n) for n in raw_nodes]
        self.order = self.top_sort()
        self.types = self.infer_types(node_feat)
        self.shapes = self.infer_shapes()
        self.slice_halves = self.infer_slice_halves()

    def top_sort(self):
        """Topological sort. Returns reversed order (inputs first)."""
        in_degree = defaultdict(int)
        for node in self.producers:
            for producer in self.producers[node]:
                in_degree[producer] += 1

        queue = deque([n for n in self.producers if in_degree[n] == 0])
        sorted_order = []

        while queue:
            node = queue.popleft()
            sorted_order.append(node)
            for producer in self.producers[node]:
                in_degree[producer] -= 1
                if in_degree[producer] == 0:
                    queue.append(producer)

        if len(sorted_order) != len(self.producers):
            raise ValueError("Graph has a cycle, topological sort not possible")

        return list(reversed(sorted_order))

    def infer_types(self, node_feat):
        """
        Extract per-node HLO element type from node_feat one-hot columns 2-20.

        Raises ValueError if a node has an unsupported type.
        """
        types = {}
        for node_id in range(len(self.nodes)):
            if self.nodes[node_id] == 41:  # skip fusion nodes
                continue
            found = False
            for col, type_name in SUPPORTED_TYPES.items():
                if node_feat[node_id, col] == 1.0:
                    types[node_id] = type_name
                    found = True
                    break
            if not found:
                raise ValueError(
                    f"Node {node_id} (opcode {self.nodes[node_id]}) has unsupported type")
        return types

    def infer_shapes(self):
        """
        Assign shapes to all nodes in the graph.

        ========= ASSUMPTIONS =========
        1. parameter to broadcast => parameter is (1, TILE)
        2. parameter to slice => parameter is (2*TILE, TILE)
        3. parameter is sliced at most once into two halves
        4. all nodes end with a tuple => replaced with series of concats

        NKI tile size is 128x128 (matching TPUv3 tiling factor of 128).

        Shape assignment strategy:
        - broadcast (13): shape (TILE, TILE), producers get (1, TILE)
        - slice (92): shape (TILE, TILE), producers get (2*TILE, TILE)
        - dynamic-slice (35): shape (TILE, TILE), start index producers get (1, 1)
        - dynamic-update-slice (36): shape (TILE, TILE), start index producers get (1, 1)
        - remaining nodes inherit shape from their producers
        - any still-unassigned nodes default to (TILE, TILE)
        """
        shapes = {}

        def set_shape(node, shape):
            if node in shapes and shapes[node] != shape:
                raise ValueError(
                    f"Shape conflict for node {node} (opcode {self.nodes[node]}): "
                    f"already {shapes[node]}, trying to set {shape}")
            shapes[node] = shape

        for node in self.order:
            producers = self.producers[node]

            if self.nodes[node] == 13:  # broadcast: producers are (1, TILE)
                set_shape(node, (TILE, TILE))
                for p in producers:
                    set_shape(p, (1, TILE))

            if self.nodes[node] == 92:  # slice: producer is (TILE, 2*TILE), slice along free dim
                set_shape(node, (TILE, TILE))
                for p in producers:
                    set_shape(p, (TILE, 2 * TILE))

            if self.nodes[node] == 35:  # dynamic-slice: start index producers are scalar
                set_shape(node, (TILE, TILE))
                if len(producers) >= 2:
                    for p in producers[1:]:
                        set_shape(p, (1, 1))

            if self.nodes[node] == 36:  # dynamic-update-slice: start index producers are scalar
                set_shape(node, (TILE, TILE))
                if len(producers) >= 3:
                    for p in producers[2:]:
                        set_shape(p, (1, 1))

        # propagate shapes from producers to consumers
        for node in self.order:
            if node not in shapes:
                for p in self.producers[node]:
                    if p in shapes:
                        set_shape(node, shapes[p])
                        break

        # default unassigned nodes to (TILE, TILE)
        for node in self.order:
            if node not in shapes:
                set_shape(node, (TILE, TILE))

        return shapes

    def infer_slice_halves(self):
        """
        For each slice (92) node, determine if it takes the first (0) or second (1) half.

        When a producer is consumed by two slice nodes, the one with the lower node index
        gets the first half (0), the other gets the second half (1).
        """
        producer_to_slices = defaultdict(list)
        for node in self.order:
            if self.nodes[node] == 92:  # slice
                producers = self.producers[node]
                if producers:
                    producer_to_slices[producers[0]].append(node)

        slice_halves = {}
        for producer, slice_nodes in producer_to_slices.items():
            for idx, sn in enumerate(sorted(slice_nodes)):
                slice_halves[sn] = idx  # 0 = first half, 1 = second half

        return slice_halves
