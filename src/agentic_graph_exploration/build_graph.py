"""Build a document graph from a folder of markdown files: nodes = documents, edges = links."""

from __future__ import annotations

import json
import re
from pathlib import Path

from agentic_graph_exploration.embeddings import DEFAULT_MODEL, get_embedder
from agentic_graph_exploration.graph import DocumentGraph, Edge, Node

MD_LINK_RE = re.compile(r'\[([^\]]*)\]\(([^)]+)\)')
WIKI_LINK_RE = re.compile(r'\[\[([^\]|]+)(?:\|([^\]]+))?\]\]')


def _first_heading(content: str) -> str | None:
    """Return the first # heading line (without the #)."""
    for line in content.splitlines():
        s = line.strip()
        if s.startswith('#'):
            return s.lstrip('#').strip()
    return None


def _node_id_from_path(rel_path: Path) -> str:
    """Stable id from path: forward slashes, no leading slash."""
    return rel_path.as_posix()


def _resolve_path(base_dir: Path, href: str, current_file: Path) -> Path | None:
    """Resolve href (relative to current_file) to a path under base_dir; None if external."""
    href = href.strip()
    if not href or '://' in href or href.startswith('#'):
        return None
    current_dir = current_file.parent
    resolved = (current_dir / href).resolve()
    try:
        resolved.relative_to(base_dir.resolve())
    except ValueError:
        return None
    return resolved


def _discover_md_files(folder: Path) -> list[Path]:
    """Recursively discover all .md files under folder."""
    return sorted(folder.rglob('*.md'))


def _parse_links(content: str, current_file: Path, base_dir: Path) -> list[tuple[str, str | None]]:
    """Parse [text](url) and [[target]]/[[target|label]]; return (resolved_node_id, link_text)."""
    results: list[tuple[str, str | None]] = []
    for match in MD_LINK_RE.finditer(content):
        link_text, url = match.group(1), match.group(2)
        resolved = _resolve_path(base_dir, url, current_file)
        if resolved is not None and resolved.suffix.lower() == '.md':
            nid = _node_id_from_path(resolved.relative_to(base_dir))
            results.append((nid, link_text or None))
    for match in WIKI_LINK_RE.finditer(content):
        target, label = match.group(1), match.group(2)
        target_clean = target.strip()
        if not target_clean.endswith('.md'):
            target_clean = target_clean + '.md'
        resolved = _resolve_path(base_dir, target_clean, current_file)
        if resolved is not None:
            nid = _node_id_from_path(resolved.relative_to(base_dir))
            results.append((nid, label.strip() if label else None))
    return results


def build_graph_from_folder(
    folder: Path,
    *,
    embed_model: str = DEFAULT_MODEL,
    max_content_chars: int = 8_000,
) -> DocumentGraph:
    """
    Build a DocumentGraph from a folder of markdown files.
    Nodes = one per .md file; edges = links between them. Nodes are embedded with the given model.
    """
    base = Path(folder).resolve()
    if not base.is_dir():
        raise NotADirectoryError(str(base))

    md_files = _discover_md_files(base)
    nodes_by_id: dict[str, Node] = {}
    edges: list[Edge] = []

    for fp in md_files:
        try:
            content = fp.read_text(encoding='utf-8', errors='replace')
        except OSError:
            continue
        rel = fp.relative_to(base)
        nid = _node_id_from_path(rel)
        label = _first_heading(content) or fp.stem
        nodes_by_id[nid] = Node(
            id=nid,
            label=label,
            content=content[:max_content_chars],
            embedding=[],  # filled below
            summary=None,
        )

    for fp in md_files:
        try:
            content = fp.read_text(encoding='utf-8', errors='replace')
        except OSError:
            continue
        rel = fp.relative_to(base)
        nid = _node_id_from_path(rel)
        for target_id, link_text in _parse_links(content, fp, base):
            if target_id in nodes_by_id:
                edges.append(Edge(source_id=nid, target_id=target_id, link_text=link_text))

    embedder = get_embedder(embed_model)
    texts = [nodes_by_id[nid].content for nid in nodes_by_id]
    embeddings = embedder(texts)
    for nid, emb in zip(nodes_by_id, embeddings, strict=True):
        node = nodes_by_id[nid]
        nodes_by_id[nid] = Node(
            id=node.id,
            label=node.label,
            content=node.content,
            embedding=emb,
            summary=node.summary,
        )

    graph = DocumentGraph(nodes=list(nodes_by_id.values()), edges=edges)
    return graph


def save_graph_to_json(graph: DocumentGraph, path: Path) -> None:
    """Write graph (nodes with embeddings, edges) to a JSON file."""
    nodes_payload: list[dict] = []
    for n in graph.nodes():
        payload: dict = {
            'id': n.id,
            'label': n.label,
            'content': n.content,
            'embedding': n.embedding,
        }
        if n.summary is not None:
            payload['summary'] = n.summary
        nodes_payload.append(payload)
    data = {
        'nodes': nodes_payload,
        'edges': [
            {'source_id': e.source_id, 'target_id': e.target_id, 'link_text': e.link_text}
            for e in graph.edges_list()
        ],
    }
    path.write_text(json.dumps(data, indent=2), encoding='utf-8')


def load_graph_from_json(path: Path) -> DocumentGraph:
    """Load a DocumentGraph from a JSON file (nodes must include embeddings)."""
    data = json.loads(path.read_text(encoding='utf-8'))
    nodes = [
        Node(
            id=n['id'],
            label=n['label'],
            content=n['content'],
            embedding=n['embedding'],
            summary=n.get('summary'),
        )
        for n in data['nodes']
    ]
    edges = [
        Edge(
            source_id=e['source_id'],
            target_id=e['target_id'],
            link_text=e.get('link_text'),
        )
        for e in data['edges']
    ]
    return DocumentGraph(nodes=nodes, edges=edges)
