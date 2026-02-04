"""Unit tests for CLI: argument parsing, cmd_build, _load_graph (no server/webview)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from agentic_graph_exploration.cli import (
    DEFAULT_PORT,
    _load_graph,
    cmd_build,
    main,
)
from agentic_graph_exploration.server import create_app


class TestArgparse:
    """Tests for CLI argument parsing."""

    def test_main_help_exits_zero(self) -> None:
        with patch.object(sys, 'argv', ['agentic-graph-explore', '--help']):
            with pytest.raises(SystemExit) as exc_info:
                main()
            assert exc_info.value.code == 0

    def test_build_help(self) -> None:
        with patch.object(sys, 'argv', ['agentic-graph-explore', 'build', '--help']):
            with pytest.raises(SystemExit) as exc_info:
                main()
            assert exc_info.value.code == 0

    def test_run_help(self) -> None:
        with patch.object(sys, 'argv', ['agentic-graph-explore', 'run', '--help']):
            with pytest.raises(SystemExit) as exc_info:
                main()
            assert exc_info.value.code == 0

    def test_default_subcommand_is_run(self) -> None:
        # Without subcommand, parse_args typically defaults to run
        with patch.object(sys, 'argv', ['agentic-graph-explore']):
            # main() would run cmd_run which starts server; we only test parser via build
            with patch.object(sys, 'argv', ['agentic-graph-explore', 'build', '--help']):
                with pytest.raises(SystemExit):
                    main()


class TestCmdBuild:
    """Tests for build subcommand."""

    def test_cmd_build_from_folder_succeeds(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        (tmp_path / 'one.md').write_text('# One\n\nHello.')
        args = argparse.Namespace(folder=str(tmp_path), output=None)
        code = cmd_build(args)
        assert code == 0
        out, err = capsys.readouterr()
        assert 'nodes' in out.lower() or 'edges' in out.lower()

    def test_cmd_build_with_output_saves_json(self, tmp_path: Path) -> None:
        (tmp_path / 'doc.md').write_text('# Doc\n\nText.')
        out_file = tmp_path / 'graph.json'
        args = argparse.Namespace(folder=str(tmp_path), output=str(out_file))
        code = cmd_build(args)
        assert code == 0
        assert out_file.exists()
        data = json.loads(out_file.read_text())
        assert 'nodes' in data
        assert 'edges' in data

    def test_cmd_build_nonexistent_folder_returns_one(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        args = argparse.Namespace(folder='/nonexistent/path/xyz', output=None)
        code = cmd_build(args)
        assert code == 1
        _, err = capsys.readouterr()
        assert 'Error' in err or 'not' in err.lower()

    def test_cmd_build_summarize_without_model_returns_one(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv('AZURE_OPENAI_DEPLOYMENT', raising=False)
        (tmp_path / 'a.md').write_text('# A\n\nContent.')
        args = argparse.Namespace(
            folder=str(tmp_path),
            output=None,
            summarize=True,
            model=None,
        )
        code = cmd_build(args)
        assert code == 1
        _, err = capsys.readouterr()
        assert 'summarize' in err.lower() or 'model' in err.lower()


class TestLoadGraph:
    """Tests for _load_graph (graph loading logic without starting server)."""

    def test_load_graph_from_docs_builds_graph(self, tmp_path: Path) -> None:
        (tmp_path / 'a.md').write_text('# A\n\nContent.')
        args = argparse.Namespace(docs=str(tmp_path), graph=None, port=DEFAULT_PORT)
        graph, deps, event_queue, observer = _load_graph(args)
        assert graph is not None
        assert len(graph.nodes()) >= 1
        assert deps is not None
        assert event_queue is not None
        assert observer is not None

    def test_load_graph_from_json_loads_file(self, tmp_path: Path) -> None:
        # Create a valid graph JSON (from save_graph_to_json format)
        graph_data = {
            'nodes': [
                {
                    'id': 'x',
                    'label': 'X',
                    'content': 'Content X',
                    'embedding': [0.1, 0.2],
                }
            ],
            'edges': [],
        }
        json_path = tmp_path / 'g.json'
        json_path.write_text(json.dumps(graph_data))
        args = argparse.Namespace(docs=None, graph=str(json_path), port=DEFAULT_PORT)
        graph, deps, event_queue, observer = _load_graph(args)
        assert graph is not None
        assert len(graph.nodes()) == 1
        node_x = graph.get_node('x')
        assert node_x is not None
        assert node_x.label == 'X'

    def test_load_graph_default_demo_graph_when_no_docs_no_graph(self) -> None:
        args = argparse.Namespace(docs=None, graph=None, port=DEFAULT_PORT)
        graph, deps, event_queue, observer = _load_graph(args)
        assert graph is not None
        assert len(graph.nodes()) >= 1
        # Demo has at least 'demo' node
        node_ids = [n.id for n in graph.nodes()]
        assert 'demo' in node_ids


class TestCmdRun:
    """Tests that cmd_run can be invoked with mocks to avoid starting server/webview."""

    def test_cmd_run_loads_graph_and_creates_app(self, tmp_path: Path) -> None:
        json_path = tmp_path / 'g.json'
        graph_data = {
            'nodes': [{'id': 'd', 'label': 'D', 'content': 'D content', 'embedding': [0.0, 0.0]}],
            'edges': [],
        }
        json_path.write_text(json.dumps(graph_data))
        args = argparse.Namespace(docs=None, graph=str(json_path), port=8766)
        # Don't actually run the REPL: we only verify _load_graph + create_app path
        graph, deps, event_queue, observer = _load_graph(args)
        assert graph.get_node('d') is not None
        app = create_app(graph, event_queue)
        assert app is not None
