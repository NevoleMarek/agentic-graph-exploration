"""Unit tests for build_graph: markdown parsing, link resolution, build/save/load."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import agentic_graph_exploration.build_graph as bg
from agentic_graph_exploration.build_graph import (
    _discover_md_files,
    _first_heading,
    _node_id_from_path,
    _parse_links,
    _resolve_path,
    build_graph_from_folder,
    load_graph_from_json,
    save_graph_to_json,
)
from agentic_graph_exploration.graph import DocumentGraph, Node


class TestFirstHeading:
    """Tests for _first_heading."""

    def test_returns_first_heading(self) -> None:
        content = '# First\n\nBody\n\n## Second'
        assert _first_heading(content) == 'First'

    def test_strips_hash_and_whitespace(self) -> None:
        content = '  ##  My Title  '
        assert _first_heading(content) == 'My Title'

    def test_returns_none_if_no_heading(self) -> None:
        assert _first_heading('No heading here') is None

    def test_returns_none_for_empty(self) -> None:
        assert _first_heading('') is None


class TestNodeIdFromPath:
    """Tests for _node_id_from_path."""

    def test_single_file(self) -> None:
        assert _node_id_from_path(Path('foo.md')) == 'foo.md'

    def test_nested_path(self) -> None:
        assert _node_id_from_path(Path('sub/dir/doc.md')) == 'sub/dir/doc.md'

    def test_forward_slashes(self) -> None:
        p = Path('a/b/c.md')
        assert '/' in _node_id_from_path(p)


class TestResolvePath:
    """Tests for _resolve_path."""

    def test_returns_none_for_empty_href(self, tmp_path: Path) -> None:
        assert _resolve_path(tmp_path, '', tmp_path / 'f.md') is None

    def test_returns_none_for_external_url(self, tmp_path: Path) -> None:
        assert _resolve_path(tmp_path, 'https://x.com/a.md', tmp_path / 'f.md') is None

    def test_returns_none_for_anchor_only(self, tmp_path: Path) -> None:
        assert _resolve_path(tmp_path, '#section', tmp_path / 'f.md') is None

    def test_resolves_relative_sibling(self, tmp_path: Path) -> None:
        (tmp_path / 'a.md').touch()
        (tmp_path / 'b.md').touch()
        resolved = _resolve_path(tmp_path, 'b.md', tmp_path / 'a.md')
        assert resolved is not None
        assert resolved.name == 'b.md'

    def test_resolves_relative_subdir(self, tmp_path: Path) -> None:
        sub = tmp_path / 'sub'
        sub.mkdir()
        (tmp_path / 'a.md').touch()
        (sub / 'b.md').touch()
        resolved = _resolve_path(tmp_path, 'sub/b.md', tmp_path / 'a.md')
        assert resolved is not None
        assert 'sub' in str(resolved)
        assert resolved.name == 'b.md'


class TestParseLinks:
    """Tests for _parse_links."""

    def test_md_link_in_same_dir(self, tmp_path: Path) -> None:
        (tmp_path / 'other.md').touch()
        content = 'See [other](other.md) here.'
        result = _parse_links(content, tmp_path / 'a.md', tmp_path)
        assert len(result) == 1
        assert result[0][0] == 'other.md'
        assert result[0][1] == 'other'

    def test_wiki_link(self, tmp_path: Path) -> None:
        (tmp_path / 'target.md').touch()
        content = 'See [[target]] or [[target|Label]].'
        result = _parse_links(content, tmp_path / 'a.md', tmp_path)
        assert len(result) >= 1
        assert any(r[0] == 'target.md' for r in result)

    def test_external_link_ignored(self, tmp_path: Path) -> None:
        content = 'See [ext](https://example.com/page.md).'
        result = _parse_links(content, tmp_path / 'a.md', tmp_path)
        assert result == []


class TestDiscoverMdFiles:
    """Tests for _discover_md_files."""

    def test_finds_md_files(self, tmp_path: Path) -> None:
        (tmp_path / 'a.md').write_text('# A')
        (tmp_path / 'b.md').write_text('# B')
        (tmp_path / 'c.txt').write_text('no')
        found = _discover_md_files(tmp_path)
        assert len(found) == 2
        names = {f.name for f in found}
        assert names == {'a.md', 'b.md'}

    def test_recursive(self, tmp_path: Path) -> None:
        (tmp_path / 'a.md').write_text('# A')
        sub = tmp_path / 'sub'
        sub.mkdir()
        (sub / 'b.md').write_text('# B')
        found = _discover_md_files(tmp_path)
        assert len(found) == 2


class TestBuildGraphFromFolder:
    """Tests for build_graph_from_folder."""

    def test_raises_for_non_directory(self, tmp_path: Path) -> None:
        not_dir = tmp_path / 'nonexistent'
        with pytest.raises(NotADirectoryError):
            build_graph_from_folder(not_dir)

    def test_builds_graph_from_md_folder(
        self,
        tmp_md_folder: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        class FakeEmbedder:
            def __call__(self, texts: list[str]) -> list[list[float]]:
                return [[0.1, 0.1, 0.1] for _ in texts]

        monkeypatch.setattr(bg, 'get_embedder', lambda _: FakeEmbedder())
        graph = build_graph_from_folder(tmp_md_folder)
        assert len(graph.nodes()) == 3
        assert len(graph.edges_list()) >= 2
        ids = {n.id for n in graph.nodes()}
        assert any('doc1' in n.id for n in graph.nodes()) or 'doc1.md' in ids

    def test_empty_folder_returns_empty_graph(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        class FakeEmbedder:
            def __call__(self, texts: list[str]) -> list[list[float]]:
                return []

        monkeypatch.setattr(bg, 'get_embedder', lambda _: FakeEmbedder())
        graph = build_graph_from_folder(tmp_path)
        assert len(graph.nodes()) == 0
        assert len(graph.edges_list()) == 0


class TestSaveLoadGraph:
    """Tests for save_graph_to_json and load_graph_from_json."""

    def test_save_and_load_roundtrip(
        self,
        sample_graph: DocumentGraph,
        tmp_path: Path,
    ) -> None:
        path = tmp_path / 'graph.json'
        save_graph_to_json(sample_graph, path)
        assert path.exists()
        loaded = load_graph_from_json(path)
        assert len(loaded.nodes()) == len(sample_graph.nodes())
        assert len(loaded.edges_list()) == len(sample_graph.edges_list())
        for n in loaded.nodes():
            orig = sample_graph.get_node(n.id)
            assert orig is not None
            assert n.id == orig.id
            assert n.label == orig.label
            assert n.content == orig.content
            assert n.embedding == orig.embedding

    def test_load_preserves_embeddings(self, tmp_path: Path) -> None:
        data = {
            'nodes': [
                {
                    'id': 'a',
                    'label': 'A',
                    'content': 'Content',
                    'embedding': [1.0, 0.0, 0.0],
                },
            ],
            'edges': [{'source_id': 'a', 'target_id': 'a', 'link_text': None}],
        }
        path = tmp_path / 'g.json'
        path.write_text(json.dumps(data), encoding='utf-8')
        graph = load_graph_from_json(path)
        n = graph.get_node('a')
        assert n is not None
        assert n.embedding == [1.0, 0.0, 0.0]

    def test_load_handles_missing_link_text(self, tmp_path: Path) -> None:
        data = {
            'nodes': [
                {'id': 'a', 'label': 'A', 'content': 'C', 'embedding': [0.0]},
            ],
            'edges': [{'source_id': 'a', 'target_id': 'a'}],
        }
        path = tmp_path / 'g.json'
        path.write_text(json.dumps(data), encoding='utf-8')
        graph = load_graph_from_json(path)
        assert len(graph.edges_list()) == 1
        assert graph.edges_list()[0].link_text is None

    def test_save_and_load_preserves_summary(self, tmp_path: Path) -> None:
        node = Node(
            id='a',
            label='A',
            content='Content',
            embedding=[1.0, 0.0],
            summary='A short summary.',
        )
        graph = DocumentGraph(nodes=[node], edges=[])
        path = tmp_path / 'g.json'
        save_graph_to_json(graph, path)
        loaded = load_graph_from_json(path)
        n = loaded.get_node('a')
        assert n is not None
        assert n.summary == 'A short summary.'

    def test_load_handles_missing_summary(self, tmp_path: Path) -> None:
        data = {
            'nodes': [
                {'id': 'a', 'label': 'A', 'content': 'C', 'embedding': [0.0]},
            ],
            'edges': [],
        }
        path = tmp_path / 'g.json'
        path.write_text(json.dumps(data), encoding='utf-8')
        graph = load_graph_from_json(path)
        n = graph.get_node('a')
        assert n is not None
        assert n.summary is None

    def test_load_raises_for_invalid_json(self, tmp_path: Path) -> None:
        path = tmp_path / 'bad.json'
        path.write_text('not valid json {', encoding='utf-8')
        with pytest.raises((json.JSONDecodeError, ValueError)):
            load_graph_from_json(path)

    def test_load_raises_for_missing_nodes_key(self, tmp_path: Path) -> None:
        path = tmp_path / 'g.json'
        path.write_text(json.dumps({'edges': []}), encoding='utf-8')
        with pytest.raises((KeyError, TypeError)):
            load_graph_from_json(path)

    def test_load_raises_for_missing_embedding_in_node(self, tmp_path: Path) -> None:
        path = tmp_path / 'g.json'
        path.write_text(
            json.dumps(
                {
                    'nodes': [{'id': 'a', 'label': 'A', 'content': 'C'}],
                    'edges': [],
                }
            ),
            encoding='utf-8',
        )
        with pytest.raises((KeyError, TypeError)):
            load_graph_from_json(path)

    def test_build_save_load_roundtrip_preserves_structure(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Build from folder, save to JSON, load from JSON; structure matches and edges valid."""
        (tmp_path / 'p.md').write_text('# P\n\nLink to [q](q.md).')
        (tmp_path / 'q.md').write_text('# Q\n\nBack to [p](p.md).')

        class FakeEmbedder:
            def __call__(self, texts: list[str]) -> list[list[float]]:
                return [[0.0, 0.0] for _ in texts]

        monkeypatch.setattr(bg, 'get_embedder', lambda _: FakeEmbedder())
        built = build_graph_from_folder(tmp_path)
        assert len(built.nodes()) >= 2
        out = tmp_path / 'out.json'
        save_graph_to_json(built, out)
        loaded = load_graph_from_json(out)
        assert len(loaded.nodes()) == len(built.nodes())
        assert len(loaded.edges_list()) == len(built.edges_list())
        node_ids = {n.id for n in loaded.nodes()}
        for e in loaded.edges_list():
            assert e.source_id in node_ids
            assert e.target_id in node_ids
        data = loaded.to_json_serializable()
        assert 'embedding' not in next(iter(data['nodes']), {})
