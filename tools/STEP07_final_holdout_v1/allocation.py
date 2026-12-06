"""Historical Stage15b balanced marginal allocation, isolated pure function."""
import numpy as np
from collections import deque
def balanced_joint_allocation(
    capacity: np.ndarray,
    *,
    marginal_target: int,
) -> tuple[np.ndarray, int]:
    """Return an exact row/column-balanced integer allocation.

    The network uses one unit-capacity edge for each possible selected parcel.
    Incremental cell costs 1, 3, 5, ... make the total cost for x selections
    equal to x^2, which favors the most even feasible joint-cell allocation.
    """

    capacity = np.asarray(
        capacity,
        dtype=np.int64,
    )

    expected_shape = (
        4,
        4,
    )

    if capacity.shape != expected_shape:
        raise ValueError(
            f"capacity shape={capacity.shape}, "
            f"expected={expected_shape}"
        )

    if (capacity < 0).any():
        raise ValueError(
            "Capacity matrix contains negative values."
        )

    row_capacity = capacity.sum(axis=1)
    column_capacity = capacity.sum(axis=0)

    if (row_capacity < marginal_target).any():
        raise RuntimeError(
            "A boundary quartile cannot support the requested marginal "
            f"target {marginal_target}: {row_capacity.tolist()}"
        )

    if (column_capacity < marginal_target).any():
        raise RuntimeError(
            "A size quartile cannot support the requested marginal "
            f"target {marginal_target}: {column_capacity.tolist()}"
        )

    row_count = 4
    column_count = 4

    source = 0
    row_offset = 1
    column_offset = row_offset + row_count
    sink = column_offset + column_count
    node_count = sink + 1

    graph: list[list[dict[str, Any]]] = [
        []
        for _ in range(node_count)
    ]

    cell_edges: dict[
        tuple[int, int],
        list[tuple[int, int]],
    ] = {
        (row, column): []
        for row in range(row_count)
        for column in range(column_count)
    }

    def add_edge(
        start: int,
        end: int,
        edge_capacity: int,
        cost: int,
        *,
        cell: tuple[int, int] | None = None,
    ) -> None:
        forward_index = len(graph[start])
        reverse_index = len(graph[end])

        graph[start].append(
            {
                "to": end,
                "rev": reverse_index,
                "capacity": int(edge_capacity),
                "original_capacity": int(edge_capacity),
                "cost": int(cost),
            }
        )

        graph[end].append(
            {
                "to": start,
                "rev": forward_index,
                "capacity": 0,
                "original_capacity": 0,
                "cost": -int(cost),
            }
        )

        if cell is not None:
            cell_edges[cell].append(
                (start, forward_index)
            )

    for row in range(row_count):
        add_edge(
            source,
            row_offset + row,
            marginal_target,
            0,
        )

    for row in range(row_count):
        for column in range(column_count):
            usable_capacity = int(
                min(
                    capacity[row, column],
                    marginal_target,
                )
            )

            for level in range(
                1,
                usable_capacity + 1,
            ):
                add_edge(
                    row_offset + row,
                    column_offset + column,
                    1,
                    2 * level - 1,
                    cell=(row, column),
                )

    for column in range(column_count):
        add_edge(
            column_offset + column,
            sink,
            marginal_target,
            0,
        )

    required_flow = (
        row_count
        * marginal_target
    )
    total_flow = 0
    total_cost = 0
    infinity = 10**30

    while total_flow < required_flow:
        distance = [
            infinity
            for _ in range(node_count)
        ]
        previous_node = [
            -1
            for _ in range(node_count)
        ]
        previous_edge = [
            -1
            for _ in range(node_count)
        ]
        in_queue = [
            False
            for _ in range(node_count)
        ]

        distance[source] = 0
        queue = deque([source])
        in_queue[source] = True

        while queue:
            node = queue.popleft()
            in_queue[node] = False

            for edge_index, edge in enumerate(
                graph[node]
            ):
                if edge["capacity"] <= 0:
                    continue

                candidate = (
                    distance[node]
                    + edge["cost"]
                )

                if candidate < distance[
                    edge["to"]
                ]:
                    distance[
                        edge["to"]
                    ] = candidate
                    previous_node[
                        edge["to"]
                    ] = node
                    previous_edge[
                        edge["to"]
                    ] = edge_index

                    if not in_queue[
                        edge["to"]
                    ]:
                        queue.append(
                            edge["to"]
                        )
                        in_queue[
                            edge["to"]
                        ] = True

        if previous_node[sink] < 0:
            raise RuntimeError(
                "Exact marginal allocation is infeasible. "
                f"target={marginal_target}, "
                f"capacity={capacity.tolist()}"
            )

        augment = (
            required_flow
            - total_flow
        )
        node = sink

        while node != source:
            start = previous_node[node]
            edge_index = previous_edge[node]
            edge = graph[start][edge_index]

            augment = min(
                augment,
                int(edge["capacity"]),
            )
            node = start

        node = sink

        while node != source:
            start = previous_node[node]
            edge_index = previous_edge[node]
            edge = graph[start][edge_index]
            reverse_index = edge["rev"]

            edge["capacity"] -= augment
            graph[node][
                reverse_index
            ]["capacity"] += augment

            total_cost += (
                augment
                * edge["cost"]
            )
            node = start

        total_flow += augment

    allocation = np.zeros_like(
        capacity,
        dtype=np.int64,
    )

    for cell, references in cell_edges.items():
        used = 0

        for start, edge_index in references:
            edge = graph[start][edge_index]
            used += (
                edge["original_capacity"]
                - edge["capacity"]
            )

        allocation[cell] = used

    expected_margin = np.full(
        row_count,
        marginal_target,
        dtype=np.int64,
    )

    if not np.array_equal(
        allocation.sum(axis=1),
        expected_margin,
    ):
        raise AssertionError(
            "Boundary-quartile margin allocation failed."
        )

    if not np.array_equal(
        allocation.sum(axis=0),
        expected_margin,
    ):
        raise AssertionError(
            "Size-quartile margin allocation failed."
        )

    if (allocation > capacity).any():
        raise AssertionError(
            "Allocation exceeds a joint-cell capacity."
        )

    return allocation, int(total_cost)
