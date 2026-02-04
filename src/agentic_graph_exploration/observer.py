"""Graph observer: trajectory recording (one step per tool call) for replay."""

from __future__ import annotations

import queue
from typing import Any, Protocol


class GraphObserver(Protocol):
    """Protocol for recording tool-level trajectory steps and seen nodes (no repeat reads)."""

    def record_semantic_retrieve(self, node_ids: list[str]) -> None: ...
    def record_read_nodes(self, node_ids: list[str]) -> None: ...
    def seen_node_ids(self) -> set[str]: ...


TrajectoryEvent = dict[str, Any]


class QueueGraphObserver:
    """
    Records one trajectory step per tool call for run_end replay.
    Tracks seen node ids per run so tools can disallow repeating reads.
    Step types: semantic_retrieve (retrieved nodes) and read_nodes (nodes read).
    """

    def __init__(self, event_queue: queue.Queue[dict[str, Any]]) -> None:
        self._queue = event_queue
        self._trajectory: list[TrajectoryEvent] = []
        self._seen_node_ids: set[str] = set()

    def record_semantic_retrieve(self, node_ids: list[str]) -> None:
        """Record one step: nodes from semantic_retrieve. Emits trajectory_step for viewer."""
        ids = list(node_ids)
        self._seen_node_ids.update(ids)
        step: TrajectoryEvent = {'type': 'semantic_retrieve', 'node_ids': ids}
        self._trajectory.append(step)
        self._queue.put({'type': 'trajectory_step', 'step': step})

    def record_read_nodes(self, node_ids: list[str]) -> None:
        """Record one step: nodes read by read_nodes. Emits trajectory_step for viewer."""
        ids = list(node_ids)
        self._seen_node_ids.update(ids)
        step: TrajectoryEvent = {'type': 'read_nodes', 'node_ids': ids}
        self._trajectory.append(step)
        self._queue.put({'type': 'trajectory_step', 'step': step})

    def seen_node_ids(self) -> set[str]:
        """Return node ids already retrieved or read this run (so tools can disallow repeats)."""
        return set(self._seen_node_ids)

    def start_run(self) -> None:
        """Clear trajectory and seen nodes for a new run. Call before agent.run."""
        self._trajectory = []
        self._seen_node_ids = set()

    def get_trajectory(self) -> list[TrajectoryEvent]:
        """Return the trajectory for the current run (after run completes)."""
        return list(self._trajectory)
