"""Graph model: Node and Edge dataclasses, DocumentGraph with traversal and retrieval APIs."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import networkx as nx

if TYPE_CHECKING:
    from collections.abc import Callable


@dataclass
class Node:
    """One markdown document in the graph."""

    id: str
    label: str
    content: str
    embedding: list[float]
    summary: str | None = None


@dataclass
class Edge:
    """A link from one document to another."""

    source_id: str
    target_id: str
    link_text: str | None = None


class DocumentGraph:
    """In-memory graph of documents and links with traversal and vector retrieval."""

    def __init__(
        self,
        nodes: list[Node] | None = None,
        edges: list[Edge] | None = None,
    ) -> None:
        self._nodes: dict[str, Node] = {}
        self._edges: list[Edge] = []
        self._g: nx.DiGraph = nx.DiGraph()
        for n in nodes or []:
            self.add_node(n)
        for e in edges or []:
            self.add_edge(e)

    def add_node(self, node: Node) -> None:
        self._nodes[node.id] = node
        self._g.add_node(
            node.id,
            label=node.label,
            content=node.content,
            embedding=node.embedding,
        )

    def add_edge(self, edge: Edge) -> None:
        self._edges.append(edge)
        self._g.add_edge(
            edge.source_id,
            edge.target_id,
            link_text=edge.link_text,
        )

    def get_node(self, node_id: str) -> Node | None:
        return self._nodes.get(node_id)

    def get_nodes_by_ids(self, node_ids: list[str]) -> list[Node]:
        """Return nodes for given ids (skip missing). Order matches input where present."""
        return [self._nodes[nid] for nid in node_ids if nid in self._nodes]

    def get_neighbors(self, node_id: str) -> list[tuple[str, str | None]]:
        """Return (neighbor_id, link_text) for each outgoing edge from node_id."""
        if not self._g.has_node(node_id):
            return []
        result: list[tuple[str, str | None]] = []
        for _, target, data in self._g.out_edges(node_id, data=True):
            link_text = data.get('link_text')
            result.append((target, link_text))
        return result

    def get_neighbors_both_directions(self, node_id: str) -> list[tuple[str, str | None, str]]:
        """Return (neighbor_id, link_text, direction) for outgoing and incoming edges."""
        if not self._g.has_node(node_id):
            return []
        result: list[tuple[str, str | None, str]] = []
        for _, target, data in self._g.out_edges(node_id, data=True):
            result.append((target, data.get('link_text'), 'outgoing'))
        for source, _, data in self._g.in_edges(node_id, data=True):
            result.append((source, data.get('link_text'), 'incoming'))
        return result

    def list_node_ids(self) -> list[str]:
        return list(self._nodes.keys())

    def search_nodes(self, keyword: str) -> list[str]:
        """Return node ids whose label or content contains keyword (case-insensitive)."""
        k = keyword.lower()
        return [
            nid for nid, n in self._nodes.items() if k in n.label.lower() or k in n.content.lower()
        ]

    def retrieve_by_embedding(
        self,
        queries: list[str],
        top_k: int,
        embed_fn: Callable[[list[str]], list[list[float]]],
    ) -> list[tuple[Node, float, list[tuple[str, str, str | None]]]]:
        """
        Embed queries, find top_k nodes per query (by cosine similarity), return nodes with scores
        and edge metadata (source_id, target_id, link_text) for edges incident to those nodes.
        """
        if not self._nodes:
            return []
        node_ids = list(self._nodes.keys())
        node_embeddings = [self._nodes[nid].embedding for nid in node_ids]

        def cosine_sim(a: list[float], b: list[float]) -> float:
            dot = sum(x * y for x, y in zip(a, b, strict=True))
            na = math.sqrt(sum(x * x for x in a))
            nb = math.sqrt(sum(x * x for x in b))
            if na == 0 or nb == 0:
                return 0.0
            return dot / (na * nb)

        query_embeddings = embed_fn(queries)
        seen: set[tuple[str, float]] = set()
        results: list[tuple[Node, float, list[tuple[str, str, str | None]]]] = []

        for q_emb in query_embeddings:
            scored = [
                (node_ids[i], cosine_sim(q_emb, node_embeddings[i])) for i in range(len(node_ids))
            ]
            scored.sort(key=lambda x: -x[1])
            for nid, score in scored[:top_k]:
                key = (nid, score)
                if key in seen:
                    continue
                seen.add(key)
                node = self._nodes[nid]
                edges_incident: list[tuple[str, str, str | None]] = []
                for e in self._edges:
                    if e.source_id == nid or e.target_id == nid:
                        edges_incident.append((e.source_id, e.target_id, e.link_text))
                results.append((node, score, edges_incident))

        return results

    def follow_edges(
        self,
        node_ids: list[str],
        direction: str = 'outgoing',
        max_hops: int = 1,
    ) -> tuple[list[Node], list[tuple[str, str, str | None]]]:
        """
        From each given node, follow edges in direction (outgoing/incoming/both) up to max_hops.
        Return (reached nodes, list of traversed edge metadata (source_id, target_id, link_text)).
        """
        if max_hops < 1:
            return ([], [])
        reached: set[str] = set(node_ids) & set(self._nodes.keys())
        traversed_edges: list[tuple[str, str, str | None]] = []
        frontier = set(reached)

        for _ in range(max_hops):
            next_frontier: set[str] = set()
            for nid in frontier:
                if nid not in self._nodes:
                    continue
                if direction == 'outgoing' or direction == 'both':
                    for _, target, data in self._g.out_edges(nid, data=True):
                        lt = data.get('link_text')
                        traversed_edges.append((nid, target, lt))
                        next_frontier.add(target)
                if direction == 'incoming' or direction == 'both':
                    for source, _, data in self._g.in_edges(nid, data=True):
                        lt = data.get('link_text')
                        traversed_edges.append((source, nid, lt))
                        next_frontier.add(source)
            reached |= next_frontier
            frontier = next_frontier

        nodes = [self._nodes[nid] for nid in reached if nid in self._nodes]
        return (nodes, traversed_edges)

    def follow_specific_edges(
        self,
        edges: list[tuple[str, str]],
    ) -> tuple[list[Node], list[tuple[str, str, str | None]]]:
        """
        Follow only the given (source_id, target_id) edges. Return (target nodes, traversed edges).
        Edges not in the graph are skipped.
        """
        traversed: list[tuple[str, str, str | None]] = []
        target_ids: set[str] = set()
        for src, tgt in edges:
            if not self._g.has_node(src) or not self._g.has_node(tgt):
                continue
            if not self._g.has_edge(src, tgt):
                continue
            target_ids.add(tgt)
            link_text = self._g.edges[src, tgt].get('link_text')
            traversed.append((src, tgt, link_text))
        nodes = [self._nodes[nid] for nid in target_ids if nid in self._nodes]
        return (nodes, traversed)

    def to_json_serializable(self) -> dict:
        """For GET /graph: nodes and edges with id, label, content (no embedding)."""
        nodes_payload: list[dict] = []
        for n in self._nodes.values():
            payload: dict = {'id': n.id, 'label': n.label, 'content': n.content}
            if n.summary is not None:
                payload['summary'] = n.summary
            nodes_payload.append(payload)
        return {
            'nodes': nodes_payload,
            'edges': [
                {'source_id': e.source_id, 'target_id': e.target_id, 'link_text': e.link_text}
                for e in self._edges
            ],
        }

    def nodes(self) -> list[Node]:
        """All nodes (for export)."""
        return list(self._nodes.values())

    def edges_list(self) -> list[Edge]:
        """All edges (for export)."""
        return list(self._edges)
