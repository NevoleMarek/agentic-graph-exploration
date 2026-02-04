"""CLI: load graph, start server in thread, open webview, REPL loop; build subcommand."""

from __future__ import annotations

import argparse
import logging
import os
import queue
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic_ai import Agent

from agentic_graph_exploration.agent import (
    AgentDeps,
    build_interleaved_trajectory,
    create_agent,
    create_azure_model,
    format_message_history,
)
from agentic_graph_exploration.build_graph import (
    build_graph_from_folder,
    load_graph_from_json,
    save_graph_to_json,
)
from agentic_graph_exploration.embeddings import get_embedder
from agentic_graph_exploration.graph import DocumentGraph, Node
from agentic_graph_exploration.observer import QueueGraphObserver
from agentic_graph_exploration.server import create_app
from agentic_graph_exploration.summarization import summarize_graph_sync

DEFAULT_PORT = 8765
SERVER_READY_TIMEOUT = 10
SERVER_READY_POLL_INTERVAL = 0.2


def _wait_for_server(port: int) -> None:
    """Block until GET http://127.0.0.1:port/ returns 200 or timeout."""
    url = f'http://127.0.0.1:{port}/'
    elapsed = 0.0
    while elapsed < SERVER_READY_TIMEOUT:
        try:
            req = urllib.request.Request(url)
            with urllib.request.urlopen(req, timeout=2) as r:
                if r.status == 200:
                    return
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(SERVER_READY_POLL_INTERVAL)
        elapsed += SERVER_READY_POLL_INTERVAL
    # Proceed anyway; webview will show connection errors or retry


def _prime_vendor_cache(port: int) -> None:
    """Fetch /vendor/cytoscape.min.js so it is cached before the viewer loads."""
    url = f'http://127.0.0.1:{port}/vendor/cytoscape.min.js'
    try:
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=25) as r:
            if r.status == 200:
                r.read()
    except (urllib.error.URLError, OSError):
        pass


def _run_uvicorn(app: FastAPI, port: int) -> None:
    uvicorn.run(app, host='127.0.0.1', port=port, log_level='warning')


def _load_graph(
    args: argparse.Namespace,
) -> tuple[DocumentGraph, AgentDeps, queue.Queue[dict[str, Any]], QueueGraphObserver]:
    """Load or build graph; return (graph, deps, event_queue, observer)."""
    event_queue: queue.Queue[dict] = queue.Queue()
    observer = QueueGraphObserver(event_queue)
    embedder = get_embedder()

    if getattr(args, 'docs', None):
        path = Path(args.docs)
        graph = build_graph_from_folder(path)
    elif getattr(args, 'graph', None):
        graph = load_graph_from_json(Path(args.graph))
    else:
        # Default: minimal demo graph (one node, no edges) so app runs
        demo_content = '# Demo\n\nSingle demo document. Use --docs path/to/md or --graph graph.json'
        emb = embedder([demo_content])[0]
        graph = DocumentGraph(
            nodes=[Node(id='demo', label='Demo', content=demo_content, embedding=emb)],
            edges=[],
        )

    deps = AgentDeps(graph=graph, observer=observer, embedder=embedder)
    return graph, deps, event_queue, observer


def cmd_build(args: argparse.Namespace) -> int:
    """Build graph from markdown folder and optionally save to JSON."""
    path = Path(args.folder)
    if not path.is_dir():
        print(f'Error: not a directory: {path}', file=sys.stderr)
        return 1
    graph = build_graph_from_folder(path)
    if getattr(args, 'summarize', False):
        deployment = getattr(args, 'model', None) or os.environ.get('AZURE_OPENAI_DEPLOYMENT')
        if not deployment:
            print(
                'Error: --summarize requires --model or AZURE_OPENAI_DEPLOYMENT',
                file=sys.stderr,
            )
            return 1
        # Ensure summarization log messages (INFO/WARNING, or DEBUG with -v) are visible
        sum_logger = logging.getLogger('agentic_graph_exploration.summarization')
        sum_logger.setLevel(logging.DEBUG if getattr(args, 'verbose', False) else logging.INFO)
        if not sum_logger.handlers:
            h = logging.StreamHandler(sys.stderr)
            h.setFormatter(logging.Formatter('%(levelname)s %(name)s: %(message)s'))
            sum_logger.addHandler(h)
        print('Summarizing nodes with LLM...', flush=True)
        try:
            summarize_graph_sync(graph, deployment=deployment)
        except ValueError as e:
            print(f'Error: {e}', file=sys.stderr)
            return 1
        except Exception as e:
            print(f'Error during summarization: {e}', file=sys.stderr)
            traceback.print_exc()
            return 1
        print(f'Summarized {len(graph.nodes())} nodes.', flush=True)
    out = getattr(args, 'output', None)
    if out:
        save_graph_to_json(graph, Path(out))
        print(f'Saved graph to {out}')
    else:
        print(f'Built graph: {len(graph.nodes())} nodes, {len(graph.edges_list())} edges')
    return 0


def _repl_loop(
    agent: Agent[AgentDeps, str],
    deps: AgentDeps,
    event_queue: queue.Queue[dict[str, Any]],
    observer: QueueGraphObserver,
    *,
    log_context: bool = False,
) -> None:
    """Run the REPL (input/run agent) in a background thread."""
    agent_logger = logging.getLogger('agentic_graph_exploration.agent')
    print('Enter a query (or exit to quit).', flush=True)
    while True:
        try:
            query = input('Query: ').strip()
        except EOFError:
            break
        if not query:
            continue
        if query.lower() in ('exit', 'quit', 'q'):
            break
        observer.start_run()
        event_queue.put({'type': 'run_start'})
        try:
            result = agent.run_sync(query, deps=deps)
            trajectory = build_interleaved_trajectory(
                observer.get_trajectory(), result.new_messages()
            )
            event_queue.put({'type': 'run_end', 'trajectory': trajectory})
            if log_context and agent_logger.isEnabledFor(logging.DEBUG):
                agent_logger.debug(
                    'Message history (context):\n%s',
                    format_message_history(result.new_messages()),
                )
            print(result.output)
        except Exception as e:
            event_queue.put({'type': 'run_end', 'trajectory': observer.get_trajectory()})
            print(f'Error: {e}', file=sys.stderr)


def cmd_run(args: argparse.Namespace) -> int:
    """Run CLI: server in thread, REPL in thread, webview on main thread (Azure OpenAI only)."""
    # Azure OpenAI: require env vars; deployment from AZURE_OPENAI_DEPLOYMENT or --model
    endpoint = os.environ.get('AZURE_OPENAI_ENDPOINT')
    api_key = os.environ.get('AZURE_OPENAI_API_KEY')
    if not endpoint or not api_key:
        print(
            'Error: Azure OpenAI is required. Set AZURE_OPENAI_ENDPOINT and '
            'AZURE_OPENAI_API_KEY in .env',
            file=sys.stderr,
        )
        return 1
    deployment = getattr(args, 'model', None) or os.environ.get('AZURE_OPENAI_DEPLOYMENT')
    if not deployment:
        print(
            'Error: Set AZURE_OPENAI_DEPLOYMENT in .env or pass --model <deployment-name>',
            file=sys.stderr,
        )
        return 1

    model = create_azure_model(deployment)
    agent = create_agent(model=model)

    graph, deps, event_queue, observer = _load_graph(args)
    port = getattr(args, 'port', DEFAULT_PORT)
    app = create_app(graph, event_queue)
    server_thread = threading.Thread(target=_run_uvicorn, args=(app, port), daemon=True)
    server_thread.start()

    _wait_for_server(port)
    _prime_vendor_cache(port)

    if getattr(args, 'verbose', False):
        log_file = getattr(args, 'log_file', None) or os.environ.get(
            'AGE_DEBUG_LOG', 'age_debug.log'
        )
        agent_logger = logging.getLogger('agentic_graph_exploration.agent')
        agent_logger.setLevel(logging.DEBUG)
        agent_logger.propagate = False
        handler = logging.FileHandler(log_file, mode='a', encoding='utf-8')
        handler.setLevel(logging.DEBUG)
        handler.setFormatter(logging.Formatter('%(asctime)s %(name)s %(levelname)s: %(message)s'))
        agent_logger.addHandler(handler)
        print(f'Agent debug logs appending to {log_file}', file=sys.stderr, flush=True)

    repl_thread = threading.Thread(
        target=_repl_loop,
        args=(agent, deps, event_queue, observer),
        kwargs={'log_context': getattr(args, 'verbose', False)},
        daemon=True,
    )
    repl_thread.start()

    try:
        import webview

        webview.create_window('Graph Viewer', f'http://127.0.0.1:{port}', width=1200, height=800)
        webview.start()
    except Exception:
        print(f'Graph viewer: http://127.0.0.1:{port}', flush=True)
    return 0


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description='Agentic graph exploration')
    sub = parser.add_subparsers(dest='cmd', required=False)
    build_p = sub.add_parser('build', help='Build graph from markdown folder')
    build_p.add_argument('folder', help='Path to folder of .md files')
    build_p.add_argument('--output', '-o', help='Write graph JSON to file')
    build_p.add_argument(
        '--summarize',
        '-s',
        action='store_true',
        help='Summarize each node via Azure OpenAI (needs --model or AZURE_OPENAI_DEPLOYMENT).',
    )
    build_p.add_argument(
        '--model',
        '-m',
        default=None,
        help='Azure OpenAI deployment name for --summarize (or AZURE_OPENAI_DEPLOYMENT from .env).',
    )
    build_p.add_argument(
        '--verbose',
        '-v',
        action='store_true',
        help='Verbose summarization: log each node (use with --summarize).',
    )
    build_p.set_defaults(func=cmd_build)

    run_p = sub.add_parser('run', help='Run explorer (server + webview + REPL)')
    run_p.add_argument('--docs', help='Path to markdown folder (build graph on startup)')
    run_p.add_argument('--graph', '-g', help='Path to pre-built graph JSON')
    run_p.add_argument(
        '--model',
        '-m',
        default=None,
        help='Azure OpenAI deployment name (overrides AZURE_OPENAI_DEPLOYMENT from .env).',
    )
    run_p.add_argument('--port', '-p', type=int, default=DEFAULT_PORT, help='Server port')
    run_p.add_argument(
        '--verbose',
        '-v',
        action='store_true',
        help='DEBUG logging: agent context, tool calls, tool results (append to file).',
    )
    run_p.add_argument(
        '--log-file',
        default=None,
        help='Debug log file when -v (default: AGE_DEBUG_LOG env or age_debug.log).',
    )
    run_p.set_defaults(func=cmd_run)

    args = parser.parse_args()
    if args.cmd is None:
        args.cmd = 'run'
        args.func = cmd_run
    return args.func(args)


if __name__ == '__main__':
    sys.exit(main())
