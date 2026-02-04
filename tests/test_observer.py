"""Unit tests for observer module: QueueGraphObserver, trajectory recording (one step per tool)."""

from __future__ import annotations

import queue

import pytest

from agentic_graph_exploration.observer import QueueGraphObserver


@pytest.fixture
def event_queue() -> queue.Queue[dict]:
    return queue.Queue()


@pytest.fixture
def observer(event_queue: queue.Queue[dict]) -> QueueGraphObserver:
    return QueueGraphObserver(event_queue)


class TestQueueGraphObserver:
    """Tests for QueueGraphObserver."""

    def test_record_semantic_retrieve_appends_one_step(self, observer: QueueGraphObserver) -> None:
        observer.record_semantic_retrieve(['n1', 'n2'])
        traj = observer.get_trajectory()
        assert len(traj) == 1
        assert traj[0]['type'] == 'semantic_retrieve'
        assert traj[0]['node_ids'] == ['n1', 'n2']

    def test_record_read_nodes_appends_one_step(self, observer: QueueGraphObserver) -> None:
        observer.record_read_nodes(['a', 'b'])
        traj = observer.get_trajectory()
        assert len(traj) == 1
        assert traj[0]['type'] == 'read_nodes'
        assert traj[0]['node_ids'] == ['a', 'b']

    def test_trajectory_one_step_per_tool_call(self, observer: QueueGraphObserver) -> None:
        observer.record_semantic_retrieve(['x'])
        observer.record_read_nodes(['x', 'y'])
        traj = observer.get_trajectory()
        assert len(traj) == 2
        assert traj[0]['type'] == 'semantic_retrieve'
        assert traj[0]['node_ids'] == ['x']
        assert traj[1]['type'] == 'read_nodes'
        assert traj[1]['node_ids'] == ['x', 'y']

    def test_start_run_clears_trajectory(self, observer: QueueGraphObserver) -> None:
        observer.record_semantic_retrieve(['x'])
        assert len(observer.get_trajectory()) == 1
        observer.start_run()
        assert len(observer.get_trajectory()) == 0

    def test_get_trajectory_returns_copy(self, observer: QueueGraphObserver) -> None:
        observer.record_semantic_retrieve(['x'])
        t1 = observer.get_trajectory()
        t2 = observer.get_trajectory()
        assert t1 is not t2
        assert t1 == t2

    def test_seen_node_ids_grows_and_clears_on_start_run(
        self, observer: QueueGraphObserver
    ) -> None:
        assert observer.seen_node_ids() == set()
        observer.record_semantic_retrieve(['n1', 'n2'])
        assert observer.seen_node_ids() == {'n1', 'n2'}
        observer.record_read_nodes(['n2', 'n3'])
        assert observer.seen_node_ids() == {'n1', 'n2', 'n3'}
        observer.start_run()
        assert observer.seen_node_ids() == set()

    def test_trajectory_shape_compatible_with_viewer_run_end(
        self, observer: QueueGraphObserver
    ) -> None:
        """Trajectory steps must match viewer expectations: type, node_ids."""
        observer.record_semantic_retrieve(['n1', 'n2'])
        observer.record_read_nodes(['n2', 'n3'])
        traj = observer.get_trajectory()
        assert len(traj) == 2
        for step in traj:
            assert 'type' in step
            assert step['type'] in ('semantic_retrieve', 'read_nodes')
            assert 'node_ids' in step
            assert isinstance(step['node_ids'], list)
        assert traj[0]['type'] == 'semantic_retrieve'
        assert traj[0]['node_ids'] == ['n1', 'n2']
        assert traj[1]['type'] == 'read_nodes'
        assert traj[1]['node_ids'] == ['n2', 'n3']
