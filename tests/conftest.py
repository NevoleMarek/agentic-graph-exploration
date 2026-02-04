"""Shared pytest fixtures for agentic-graph-exploration tests."""

from __future__ import annotations

import queue
from pathlib import Path
from typing import Protocol

import pytest

from agentic_graph_exploration.graph import DocumentGraph, Edge, Node
from agentic_graph_exploration.observer import QueueGraphObserver

pytest_plugins = ['pytest_asyncio']


class EmbedderLike(Protocol):
    """Protocol for embedder used in tests."""

    def __call__(self, texts: list[str]) -> list[list[float]]: ...


@pytest.fixture
def sample_node_a() -> Node:
    """Single node with id 'a'."""
    return Node(
        id='a',
        label='Doc A',
        content='Content of document A. Hello world.',
        embedding=[1.0, 0.0, 0.0],
    )


@pytest.fixture
def sample_node_b() -> Node:
    """Single node with id 'b'."""
    return Node(
        id='b',
        label='Doc B',
        content='Content of document B. Foo bar.',
        embedding=[0.0, 1.0, 0.0],
    )


@pytest.fixture
def sample_node_c() -> Node:
    """Single node with id 'c'."""
    return Node(
        id='c',
        label='Doc C',
        content='Content of document C. Baz qux.',
        embedding=[0.0, 0.0, 1.0],
    )


@pytest.fixture
def sample_edges() -> list[Edge]:
    """Edges: a -> b, a -> c, b -> c."""
    return [
        Edge(source_id='a', target_id='b', link_text='see B'),
        Edge(source_id='a', target_id='c', link_text=None),
        Edge(source_id='b', target_id='c', link_text='see C'),
    ]


@pytest.fixture
def sample_graph(
    sample_node_a: Node,
    sample_node_b: Node,
    sample_node_c: Node,
    sample_edges: list[Edge],
) -> DocumentGraph:
    """DocumentGraph with three nodes (a, b, c) and edges a->b, a->c, b->c."""
    return DocumentGraph(
        nodes=[sample_node_a, sample_node_b, sample_node_c],
        edges=sample_edges,
    )


@pytest.fixture
def event_queue() -> queue.Queue[dict]:
    """Thread-safe queue for SSE events."""
    return queue.Queue()


@pytest.fixture
def queue_observer(event_queue: queue.Queue[dict]) -> QueueGraphObserver:
    """QueueGraphObserver backed by event_queue."""
    return QueueGraphObserver(event_queue)


@pytest.fixture
def mock_embedder() -> EmbedderLike:
    """Embedder that returns fixed 3-dim unit vectors (cosine similarity tests)."""

    class MockEmbedder:
        def __call__(self, texts: list[str]) -> list[list[float]]:
            return [[1.0 if i == j else 0.0 for j in range(3)] for i in range(len(texts))]

    return MockEmbedder()


@pytest.fixture
def tmp_md_folder(tmp_path: Path) -> Path:
    """Create a temporary folder with sample markdown files and links."""
    (tmp_path / 'doc1.md').write_text(
        '# First Doc\n\nSee [second](doc2.md) and [third](doc3.md).\n\n[[doc2]].'
    )
    (tmp_path / 'doc2.md').write_text('# Second Doc\n\nLinks to [first](doc1.md).')
    (tmp_path / 'doc3.md').write_text('# Third Doc\n\nNo links.')
    return tmp_path
