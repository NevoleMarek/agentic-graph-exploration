"""Unit tests for FastAPI server: create_app, GET /, GET /graph, GET /events (SSE)."""

from __future__ import annotations

import json
import queue
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agentic_graph_exploration import server as server_module
from agentic_graph_exploration.graph import DocumentGraph, Edge, Node
from agentic_graph_exploration.observer import QueueGraphObserver
from agentic_graph_exploration.server import create_app


@pytest.fixture
def sample_graph() -> DocumentGraph:
    nodes = [
        Node(id='n1', label='Node 1', content='Content 1', embedding=[0.1, 0.2]),
        Node(id='n2', label='Node 2', content='Content 2', embedding=[0.3, 0.4]),
    ]
    edges = [Edge(source_id='n1', target_id='n2', link_text='link')]
    return DocumentGraph(nodes=nodes, edges=edges)


@pytest.fixture
def event_queue() -> queue.Queue[dict]:
    return queue.Queue()


@pytest.fixture
def app(sample_graph: DocumentGraph, event_queue: queue.Queue[dict]) -> FastAPI:
    return create_app(sample_graph, event_queue)


@pytest.fixture
def client(app: FastAPI) -> TestClient:
    return TestClient(app)


class TestIndex:
    """Tests for GET /."""

    def test_index_returns_html(self, client: TestClient) -> None:
        response = client.get('/')
        assert response.status_code == 200
        assert 'text/html' in response.headers.get('content-type', '')

    def test_index_contains_viewer_markup(self, client: TestClient) -> None:
        response = client.get('/')
        body = response.text
        assert 'graph' in body.lower() or 'Graph' in body
        assert 'Node content' in body or 'node-content' in body
        assert 'Previous' in body or 'Next' in body


class TestGraphEndpoint:
    """Tests for GET /graph."""

    def test_graph_returns_json_with_nodes_and_edges(self, client: TestClient) -> None:
        response = client.get('/graph')
        assert response.status_code == 200
        data = response.json()
        assert 'nodes' in data
        assert 'edges' in data

    def test_graph_nodes_have_id_label_content(
        self, client: TestClient, sample_graph: DocumentGraph
    ) -> None:
        response = client.get('/graph')
        data = response.json()
        assert len(data['nodes']) == len(sample_graph.nodes())
        for node in data['nodes']:
            assert 'id' in node
            assert 'label' in node
            assert 'content' in node
            assert 'embedding' not in node

    def test_graph_edges_have_source_target_link_text(self, client: TestClient) -> None:
        response = client.get('/graph')
        data = response.json()
        assert len(data['edges']) >= 1
        for edge in data['edges']:
            assert 'source_id' in edge
            assert 'target_id' in edge
            assert 'link_text' in edge

    def test_graph_loaded_node_ids_unique(self, client: TestClient) -> None:
        """Graph response must have unique node ids (viewer builds nodesMap by id)."""
        response = client.get('/graph')
        data = response.json()
        ids = [n['id'] for n in data['nodes']]
        assert len(ids) == len(set(ids)), 'Duplicate node ids in graph response'

    def test_graph_loaded_all_edge_endpoints_in_nodes(self, client: TestClient) -> None:
        """Every edge source_id and target_id must reference an existing node."""
        response = client.get('/graph')
        data = response.json()
        node_ids = {n['id'] for n in data['nodes']}
        for edge in data['edges']:
            assert edge['source_id'] in node_ids, (
                f'Edge source_id {edge["source_id"]!r} not in nodes'
            )
            assert edge['target_id'] in node_ids, (
                f'Edge target_id {edge["target_id"]!r} not in nodes'
            )

    def test_graph_loaded_matches_document_graph(
        self, client: TestClient, sample_graph: DocumentGraph
    ) -> None:
        """GET /graph must return data that matches the loaded DocumentGraph."""
        response = client.get('/graph')
        assert response.status_code == 200
        data = response.json()
        assert len(data['nodes']) == len(sample_graph.nodes())
        assert len(data['edges']) == len(sample_graph.edges_list())
        loaded_ids = {n['id'] for n in data['nodes']}
        assert loaded_ids == {n.id for n in sample_graph.nodes()}
        for node in data['nodes']:
            orig = sample_graph.get_node(node['id'])
            assert orig is not None
            assert node['id'] == orig.id
            assert node['label'] == orig.label
            assert node['content'] == orig.content
            assert 'embedding' not in node
        for edge in data['edges']:
            assert edge['source_id'] in loaded_ids
            assert edge['target_id'] in loaded_ids

    def test_graph_response_contains_no_embedding(self, client: TestClient) -> None:
        """GET /graph must never expose embeddings (size and privacy)."""
        response = client.get('/graph')
        data = response.json()
        for node in data['nodes']:
            assert 'embedding' not in node, 'Embeddings must not be sent to viewer'


class TestEventsSSE:
    """Tests for GET /events SSE endpoint.

    Note: Calling GET /events with TestClient would hang because the SSE
    endpoint never closes the response and TestClient waits for completion.
    We verify the route is registered and that create_app wires the endpoint.
    """

    def test_events_route_is_registered(self, app: FastAPI) -> None:
        routes = [r.path for r in app.routes if hasattr(r, 'path')]
        assert '/events' in routes or any(getattr(r, 'path', None) == '/events' for r in app.routes)


class TestViewerLoadReplication:
    """Replicate the browser load sequence to catch viewer-not-displaying issues."""

    def test_viewer_html_has_no_blocking_vendor_script_in_head(self, client: TestClient) -> None:
        """Head must not block on vendor script so body can render immediately."""
        response = client.get('/')
        assert response.status_code == 200
        html = response.text
        head_end = html.find('</head>')
        assert head_end != -1
        head = html[: head_end + 7]
        assert '/vendor/vis-network.min.js' not in head, (
            'Vendor script in head blocks parsing; body never renders (endless loading). '
            'Load vendor script dynamically at end of body instead.'
        )

    def test_viewer_html_has_all_required_element_ids(self, client: TestClient) -> None:
        """All element ids used by the viewer script must exist in the HTML."""
        response = client.get('/')
        html = response.text
        required_ids = [
            'graph',
            'node-content',
            'node-title',
            'context-content',
            'prev',
            'next',
            'step-info',
        ]
        for eid in required_ids:
            assert f'id="{eid}"' in html or f"id='{eid}'" in html, (
                f'Missing element id="{eid}" required by viewer script'
            )

    def test_viewer_html_uses_fetch_and_loads_graph_library(self, client: TestClient) -> None:
        """Viewer must load graph via fetch('/graph') and load Cytoscape from /vendor."""
        response = client.get('/')
        html = response.text
        assert "fetch('/graph')" in html or 'fetch("/graph")' in html
        assert '/vendor/cytoscape.min.js' in html
        assert 'cytoscape' in html

    def test_viewer_html_has_graph_container_and_loading_placeholder(
        self, client: TestClient
    ) -> None:
        """Graph container must exist with a visible placeholder so user sees something."""
        response = client.get('/')
        html = response.text
        assert 'id="graph"' in html or "id='graph'" in html
        assert 'Loading graph' in html or 'loading' in html.lower()

    def test_viewer_html_has_context_pane_markup(self, client: TestClient) -> None:
        """Agent context pane must be present and wired to context-content."""
        response = client.get('/')
        html = response.text
        assert 'Agent context' in html or 'context-title' in html
        assert 'id="context-content"' in html or "id='context-content'" in html

    def test_graph_endpoint_returns_valid_structure_for_viewer(self, client: TestClient) -> None:
        """Viewer fetch('/graph') expects { nodes: [...], edges: [...] } with expected shape."""
        response = client.get('/graph')
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data.get('nodes'), list)
        assert isinstance(data.get('edges'), list)
        for node in data['nodes']:
            assert 'id' in node
            assert 'label' in node
            assert 'content' in node
        for edge in data['edges']:
            assert 'source_id' in edge
            assert 'target_id' in edge

    def test_vendor_cytoscape_returns_js(self, client: TestClient) -> None:
        """GET /vendor/cytoscape.min.js must return 200 and application/javascript."""
        mock_js = b'/* mock */ typeof cytoscape !== "undefined";'
        with patch.object(server_module, '_cached_cytoscape', None):
            with patch('urllib.request.urlopen') as mock_open:
                mock_resp = mock_open.return_value.__enter__.return_value
                mock_resp.read.return_value = mock_js
                response = client.get('/vendor/cytoscape.min.js')
        assert response.status_code == 200
        assert 'application/javascript' in response.headers.get('content-type', '')
        assert len(response.content) > 0

    def test_full_viewer_load_sequence_succeeds(self, client: TestClient) -> None:
        """Replicate full load: GET /, GET /graph, GET /vendor/cytoscape.min.js (mocked)."""
        index = client.get('/')
        assert index.status_code == 200
        assert 'id="graph"' in index.text or "id='graph'" in index.text

        graph = client.get('/graph')
        assert graph.status_code == 200
        g = graph.json()
        assert 'nodes' in g
        assert 'edges' in g

        mock_js = b'window.cytoscape = function() {};'
        with patch.object(server_module, '_cached_cytoscape', None):
            with patch('urllib.request.urlopen') as mock_open:
                mock_resp = mock_open.return_value.__enter__.return_value
                mock_resp.read.return_value = mock_js
                vendor = client.get('/vendor/cytoscape.min.js')
        assert vendor.status_code == 200
        assert vendor.headers.get('content-type', '').startswith('application/javascript')

    def test_run_end_trajectory_shape_is_viewer_parseable(
        self, client: TestClient, sample_graph: DocumentGraph, event_queue: queue.Queue[dict]
    ) -> None:
        """run_end event with trajectory must be parseable by viewer JS (type, node_ids)."""
        observer = QueueGraphObserver(event_queue)
        observer.record_semantic_retrieve(['n1', 'n2'])
        observer.record_read_nodes(['n2', 'n3'])
        traj = observer.get_trajectory()
        event = {'type': 'run_end', 'trajectory': traj}
        event_queue.put(event)
        # Viewer expects trajectory[i].type, .node_ids
        assert len(traj) == 2
        assert traj[0]['type'] == 'semantic_retrieve'
        assert traj[0]['node_ids'] == ['n1', 'n2']
        assert traj[1]['type'] == 'read_nodes'
        assert traj[1]['node_ids'] == ['n2', 'n3']
        # Serialize as viewer would receive (SSE sends json.dumps(event))
        payload = json.dumps(event)
        parsed = json.loads(payload)
        assert parsed['type'] == 'run_end'
        assert len(parsed['trajectory']) == 2
        assert parsed['trajectory'][1]['node_ids'] == ['n2', 'n3']
