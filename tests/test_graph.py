"""Unit tests for graph module: Node, Edge, DocumentGraph."""

from __future__ import annotations

from conftest import EmbedderLike

from agentic_graph_exploration.graph import DocumentGraph, Edge, Node


class TestNode:
    """Tests for Node dataclass."""

    def test_node_creation(self) -> None:
        n = Node(id='x', label='X', content='body', embedding=[0.1, 0.2])
        assert n.id == 'x'
        assert n.label == 'X'
        assert n.content == 'body'
        assert n.embedding == [0.1, 0.2]

    def test_node_equality_by_value(self) -> None:
        n1 = Node(id='a', label='A', content='c', embedding=[1.0])
        n2 = Node(id='a', label='A', content='c', embedding=[1.0])
        assert n1.id == n2.id
        assert n1.embedding == n2.embedding


class TestEdge:
    """Tests for Edge dataclass."""

    def test_edge_creation_with_link_text(self) -> None:
        e = Edge(source_id='a', target_id='b', link_text='go')
        assert e.source_id == 'a'
        assert e.target_id == 'b'
        assert e.link_text == 'go'

    def test_edge_creation_without_link_text(self) -> None:
        e = Edge(source_id='a', target_id='b')
        assert e.link_text is None


class TestDocumentGraph:
    """Tests for DocumentGraph."""

    def test_empty_graph(self) -> None:
        g = DocumentGraph()
        assert g.list_node_ids() == []
        assert g.get_node('x') is None
        assert g.get_neighbors('x') == []
        assert g.nodes() == []
        assert g.edges_list() == []

    def test_add_node(self, sample_node_a: Node) -> None:
        g = DocumentGraph()
        g.add_node(sample_node_a)
        assert g.list_node_ids() == ['a']
        assert g.get_node('a') is sample_node_a
        assert g.get_node('b') is None

    def test_add_edge(self, sample_node_a: Node, sample_node_b: Node) -> None:
        g = DocumentGraph(nodes=[sample_node_a, sample_node_b])
        g.add_edge(Edge(source_id='a', target_id='b', link_text='link'))
        assert len(g.edges_list()) == 1
        assert g.get_neighbors('a') == [('b', 'link')]
        assert g.get_neighbors('b') == []

    def test_get_neighbors_empty_for_unknown_node(self, sample_graph: DocumentGraph) -> None:
        assert sample_graph.get_neighbors('nonexistent') == []

    def test_get_nodes_by_ids(self, sample_graph: DocumentGraph) -> None:
        nodes = sample_graph.get_nodes_by_ids(['a', 'c', 'b'])
        assert [n.id for n in nodes] == ['a', 'c', 'b']
        assert nodes[0].label == 'Doc A'
        assert nodes[2].label == 'Doc B'

    def test_get_nodes_by_ids_skips_missing(self, sample_graph: DocumentGraph) -> None:
        nodes = sample_graph.get_nodes_by_ids(['a', 'nonexistent', 'b'])
        assert [n.id for n in nodes] == ['a', 'b']

    def test_get_neighbors_outgoing(
        self,
        sample_graph: DocumentGraph,
    ) -> None:
        neighbors = sample_graph.get_neighbors('a')
        assert set(neighbors) == {('b', 'see B'), ('c', None)}
        assert sample_graph.get_neighbors('b') == [('c', 'see C')]
        assert sample_graph.get_neighbors('c') == []

    def test_get_neighbors_both_directions(
        self,
        sample_graph: DocumentGraph,
    ) -> None:
        both = sample_graph.get_neighbors_both_directions('b')
        assert ('a', 'see B', 'incoming') in both
        assert ('c', 'see C', 'outgoing') in both

    def test_list_node_ids(self, sample_graph: DocumentGraph) -> None:
        ids = sample_graph.list_node_ids()
        assert set(ids) == {'a', 'b', 'c'}
        assert len(ids) == 3

    def test_search_nodes_by_label(self, sample_graph: DocumentGraph) -> None:
        assert 'a' in sample_graph.search_nodes('Doc A')
        assert sample_graph.search_nodes('Doc A') == ['a']

    def test_search_nodes_by_content(self, sample_graph: DocumentGraph) -> None:
        result = sample_graph.search_nodes('Hello')
        assert 'a' in result
        result = sample_graph.search_nodes('Foo bar')
        assert 'b' in result

    def test_search_nodes_case_insensitive(self, sample_graph: DocumentGraph) -> None:
        assert 'a' in sample_graph.search_nodes('hello')
        assert 'a' in sample_graph.search_nodes('DOC A')

    def test_search_nodes_no_match(self, sample_graph: DocumentGraph) -> None:
        assert sample_graph.search_nodes('xyznone') == []

    def test_retrieve_by_embedding_empty_graph(self, mock_embedder: EmbedderLike) -> None:
        g = DocumentGraph()
        result = g.retrieve_by_embedding(['query'], top_k=1, embed_fn=mock_embedder)
        assert result == []

    def test_retrieve_by_embedding_single_query(
        self,
        sample_graph: DocumentGraph,
        mock_embedder: EmbedderLike,
    ) -> None:
        # First query gets embedding [1,0,0] -> best match is node 'a' (embedding [1,0,0])
        result = sample_graph.retrieve_by_embedding(['q1'], top_k=2, embed_fn=mock_embedder)
        assert len(result) >= 1
        node, score, edges_incident = result[0]
        assert node.id == 'a'
        assert 0.99 <= score <= 1.01
        assert len(edges_incident) == 2  # a->b, a->c

    def test_retrieve_by_embedding_multiple_queries(
        self,
        sample_graph: DocumentGraph,
        mock_embedder: EmbedderLike,
    ) -> None:
        result = sample_graph.retrieve_by_embedding(['q1', 'q2'], top_k=1, embed_fn=mock_embedder)
        assert len(result) >= 1
        ids = [r[0].id for r in result]
        assert 'a' in ids or 'b' in ids

    def test_follow_edges_max_hops_zero(self, sample_graph: DocumentGraph) -> None:
        nodes, edges = sample_graph.follow_edges(['a'], direction='outgoing', max_hops=0)
        assert nodes == []
        assert edges == []

    def test_follow_edges_outgoing_one_hop(self, sample_graph: DocumentGraph) -> None:
        nodes, traversed = sample_graph.follow_edges(['a'], direction='outgoing', max_hops=1)
        assert len(nodes) == 3  # a, b, c (starting + reached)
        node_ids = {n.id for n in nodes}
        assert node_ids == {'a', 'b', 'c'}
        assert len(traversed) == 2  # a->b, a->c

    def test_follow_edges_outgoing_two_hops(self, sample_graph: DocumentGraph) -> None:
        nodes, traversed = sample_graph.follow_edges(['a'], direction='outgoing', max_hops=2)
        assert len(nodes) == 3
        assert len(traversed) == 3  # a->b, a->c, b->c

    def test_follow_edges_incoming(self, sample_graph: DocumentGraph) -> None:
        nodes, traversed = sample_graph.follow_edges(['c'], direction='incoming', max_hops=1)
        assert {n.id for n in nodes} == {'a', 'b', 'c'}
        assert len(traversed) == 2  # a->c, b->c

    def test_follow_edges_both(self, sample_graph: DocumentGraph) -> None:
        nodes, traversed = sample_graph.follow_edges(['b'], direction='both', max_hops=1)
        assert {n.id for n in nodes} == {'a', 'b', 'c'}
        assert len(traversed) >= 2

    def test_follow_edges_multiple_start_nodes(self, sample_graph: DocumentGraph) -> None:
        nodes, _ = sample_graph.follow_edges(['a', 'b'], direction='outgoing', max_hops=1)
        assert {n.id for n in nodes} == {'a', 'b', 'c'}

    def test_follow_edges_unknown_node_id(self, sample_graph: DocumentGraph) -> None:
        nodes, traversed = sample_graph.follow_edges(
            ['nonexistent'], direction='outgoing', max_hops=1
        )
        assert nodes == []
        assert traversed == []

    def test_follow_specific_edges_empty_list(self, sample_graph: DocumentGraph) -> None:
        """follow_specific_edges with no edges returns empty nodes and traversed."""
        nodes, traversed = sample_graph.follow_specific_edges([])
        assert nodes == []
        assert traversed == []

    def test_follow_specific_edges_valid_single(self, sample_graph: DocumentGraph) -> None:
        """follow_specific_edges with one valid edge returns target node and that edge."""
        nodes, traversed = sample_graph.follow_specific_edges([('a', 'b')])
        assert len(nodes) == 1
        assert nodes[0].id == 'b'
        assert len(traversed) == 1
        assert traversed[0] == ('a', 'b', 'see B')

    def test_follow_specific_edges_valid_multiple(self, sample_graph: DocumentGraph) -> None:
        """follow_specific_edges with multiple valid edges returns all target nodes."""
        nodes, traversed = sample_graph.follow_specific_edges([('a', 'b'), ('a', 'c'), ('b', 'c')])
        assert {n.id for n in nodes} == {'b', 'c'}
        assert len(traversed) == 3
        edge_set = {(src, tgt) for src, tgt, _ in traversed}
        assert edge_set == {('a', 'b'), ('a', 'c'), ('b', 'c')}

    def test_follow_specific_edges_nonexistent_skipped(self, sample_graph: DocumentGraph) -> None:
        """Edges with missing nodes or missing edge in graph are skipped."""
        nodes, traversed = sample_graph.follow_specific_edges(
            [
                ('nonexistent', 'b'),
                ('a', 'b'),
                ('a', 'nonexistent'),
                ('x', 'y'),
            ]
        )
        assert len(nodes) == 1
        assert nodes[0].id == 'b'
        assert len(traversed) == 1
        assert traversed[0][:2] == ('a', 'b')

    def test_follow_specific_edges_nonexistent_edge_skipped(
        self, sample_graph: DocumentGraph
    ) -> None:
        """Requesting an edge that does not exist (e.g. b->a) is skipped."""
        nodes, traversed = sample_graph.follow_specific_edges([('b', 'a')])
        assert nodes == []
        assert traversed == []

    def test_to_json_serializable(self, sample_graph: DocumentGraph) -> None:
        data = sample_graph.to_json_serializable()
        assert 'nodes' in data
        assert 'edges' in data
        assert len(data['nodes']) == 3
        assert len(data['edges']) == 3
        for n in data['nodes']:
            assert 'id' in n
            assert 'label' in n
            assert 'content' in n
            assert 'embedding' not in n
        for e in data['edges']:
            assert 'source_id' in e
            assert 'target_id' in e

    def test_to_json_serializable_includes_summary_when_present(self) -> None:
        node = Node(
            id='x',
            label='X',
            content='Content',
            embedding=[0.0],
            summary='Summary of X',
        )
        graph = DocumentGraph(nodes=[node], edges=[])
        data = graph.to_json_serializable()
        assert len(data['nodes']) == 1
        assert data['nodes'][0].get('summary') == 'Summary of X'

    def test_nodes_and_edges_list(self, sample_graph: DocumentGraph) -> None:
        assert len(sample_graph.nodes()) == 3
        assert len(sample_graph.edges_list()) == 3
