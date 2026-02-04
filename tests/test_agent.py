"""Unit tests for agent module: create_agent, AgentDeps, tools (semantic_retrieve, read_nodes)."""

from __future__ import annotations

import queue
from typing import cast

import pytest
from conftest import EmbedderLike
from pydantic_ai import ModelRequest, ModelResponse, TextPart, ToolCallPart, UserPromptPart
from pydantic_ai.models.test import TestModel

from agentic_graph_exploration.agent import (
    AgentDeps,
    build_interleaved_trajectory,
    create_agent,
)
from agentic_graph_exploration.embeddings import Embedder
from agentic_graph_exploration.graph import DocumentGraph, Edge, Node
from agentic_graph_exploration.observer import QueueGraphObserver


@pytest.fixture
def event_queue() -> queue.Queue[dict]:
    return queue.Queue()


@pytest.fixture
def queue_observer(event_queue: queue.Queue[dict]) -> QueueGraphObserver:
    return QueueGraphObserver(event_queue)


@pytest.fixture
def mock_embedder() -> EmbedderLike:
    """Embedder returning 3-dim unit vectors for cosine similarity tests."""

    class MockEmbedder:
        def __call__(self, texts: list[str]) -> list[list[float]]:
            return [[1.0 if i == j else 0.0 for j in range(3)] for i in range(len(texts))]

    return MockEmbedder()


@pytest.fixture
def sample_graph() -> DocumentGraph:
    nodes = [
        Node(id='a', label='A', content='Content A', embedding=[1.0, 0.0, 0.0]),
        Node(id='b', label='B', content='Content B', embedding=[0.0, 1.0, 0.0]),
        Node(id='c', label='C', content='Content C', embedding=[0.0, 0.0, 1.0]),
    ]
    edges = [
        Edge(source_id='a', target_id='b', link_text='to B'),
        Edge(source_id='b', target_id='c', link_text='to C'),
    ]
    return DocumentGraph(nodes=nodes, edges=edges)


@pytest.fixture
def agent_deps(
    sample_graph: DocumentGraph,
    queue_observer: QueueGraphObserver,
    mock_embedder: EmbedderLike,
) -> AgentDeps:
    return AgentDeps(
        graph=sample_graph,
        observer=queue_observer,
        embedder=cast(Embedder, mock_embedder),
    )


class TestCreateAgent:
    """Tests for create_agent (using TestModel to avoid OpenAI API key)."""

    def test_returns_agent_with_deps_type(self) -> None:
        agent = create_agent(model=TestModel())
        assert agent is not None
        assert agent.deps_type is AgentDeps

    def test_agent_has_semantic_retrieve_and_read_nodes_tools(self) -> None:
        agent = create_agent(model=TestModel())
        tool_names = list(agent._function_toolset.tools.keys())
        assert 'semantic_retrieve' in tool_names
        assert 'read_nodes' in tool_names


class TestAgentRunWithTestModel:
    """Tests that run the agent with pydantic_ai TestModel (no real LLM)."""

    @pytest.mark.asyncio
    async def test_agent_run_calls_tools_and_records_trajectory_steps(
        self,
        agent_deps: AgentDeps,
        queue_observer: QueueGraphObserver,
    ) -> None:
        agent = create_agent(model=TestModel(call_tools='all', custom_output_text='Done.'))
        result = await agent.run('Find documents about A.', deps=agent_deps)
        assert result.output is not None
        traj = queue_observer.get_trajectory()
        assert len(traj) >= 1
        assert any(s.get('type') == 'semantic_retrieve' for s in traj)
        # May also have read_nodes steps

    @pytest.mark.asyncio
    async def test_agent_run_with_empty_graph_completes(
        self,
        queue_observer: QueueGraphObserver,
        mock_embedder: EmbedderLike,
    ) -> None:
        empty_graph = DocumentGraph(nodes=[], edges=[])
        deps = AgentDeps(
            graph=empty_graph,
            observer=queue_observer,
            embedder=cast(Embedder, mock_embedder),
        )
        agent = create_agent(model=TestModel(call_tools='all', custom_output_text='Done.'))
        result = await agent.run('Find anything.', deps=deps)
        assert result.output is not None

    @pytest.mark.asyncio
    async def test_agent_run_trajectory_compatible_with_run_end(
        self, agent_deps: AgentDeps, queue_observer: QueueGraphObserver
    ) -> None:
        """Trajectory from agent.run must be usable in run_end event (viewer replay)."""
        agent = create_agent(model=TestModel(call_tools='all', custom_output_text='Done.'))
        await agent.run('Find documents about A.', deps=agent_deps)
        traj = queue_observer.get_trajectory()
        assert len(traj) >= 1
        for step in traj:
            assert 'type' in step
            assert step['type'] in ('semantic_retrieve', 'read_nodes')
            assert 'node_ids' in step
            assert isinstance(step['node_ids'], list)
            if step['type'] == 'read_nodes':
                # read_nodes has no edges
                pass


class TestBuildInterleavedTrajectory:
    """Tests for build_interleaved_trajectory (LLM text + tool steps for viewer)."""

    def test_interleaves_text_and_tool_steps(self) -> None:
        tool_trajectory = [
            {'type': 'semantic_retrieve', 'node_ids': ['n1']},
            {'type': 'read_nodes', 'node_ids': ['n2']},
        ]
        messages: list[ModelRequest | ModelResponse] = [
            ModelRequest(parts=[UserPromptPart(content='Find n1.')]),
            ModelResponse(
                parts=[
                    TextPart(content='Searching...'),
                    ToolCallPart('semantic_retrieve', '{}'),
                    TextPart(content='Reading node.'),
                    ToolCallPart('read_nodes', '{}'),
                    TextPart(content='Done.'),
                ]
            ),
        ]
        out = build_interleaved_trajectory(tool_trajectory, messages)
        assert len(out) == 5
        assert out[0]['type'] == 'llm_text'
        assert out[0]['content'] == 'Searching...'
        assert out[1]['type'] == 'semantic_retrieve'
        assert out[1]['node_ids'] == ['n1']
        assert out[2]['type'] == 'llm_text'
        assert out[2]['content'] == 'Reading node.'
        assert out[3]['type'] == 'read_nodes'
        assert out[3]['node_ids'] == ['n2']
        assert out[4]['type'] == 'llm_text'
        assert out[4]['content'] == 'Done.'

    def test_skips_empty_text_parts(self) -> None:
        tool_trajectory = [{'type': 'semantic_retrieve', 'node_ids': ['n1']}]
        messages = [
            ModelResponse(
                parts=[TextPart(content='  \n  '), ToolCallPart('semantic_retrieve', '{}')]
            ),
        ]
        out = build_interleaved_trajectory(tool_trajectory, messages)
        assert len(out) == 1
        assert out[0]['type'] == 'semantic_retrieve'

    def test_ignores_model_request(self) -> None:
        tool_trajectory: list[dict] = []
        messages: list[ModelRequest | ModelResponse] = [
            ModelRequest(parts=[UserPromptPart(content='Hi.')]),
        ]
        out = build_interleaved_trajectory(tool_trajectory, messages)
        assert out == []


class TestAgentDeps:
    """Tests for AgentDeps dataclass."""

    def test_agent_deps_holds_graph_observer_embedder(
        self,
        sample_graph: DocumentGraph,
        queue_observer: QueueGraphObserver,
        mock_embedder: EmbedderLike,
    ) -> None:
        deps = AgentDeps(
            graph=sample_graph,
            observer=queue_observer,
            embedder=cast(Embedder, mock_embedder),
        )
        assert deps.graph is sample_graph
        assert deps.observer is queue_observer
        assert deps.embedder is mock_embedder
