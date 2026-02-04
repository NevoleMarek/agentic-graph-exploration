"""Pydantic AI agent with semantic retrieval and follow-edges tools over the document graph."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from openai import AsyncAzureOpenAI
from pydantic_ai import (
    Agent,
    ModelRequest,
    ModelResponse,
    RunContext,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import Model
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from agentic_graph_exploration.embeddings import Embedder
from agentic_graph_exploration.graph import DocumentGraph
from agentic_graph_exploration.observer import GraphObserver

logger = logging.getLogger(__name__)

# Truncate tool result and message content in logs for readability
LOG_CONTENT_MAX_LEN = 2000


@dataclass
class AgentDeps:
    """Dependencies for the graph agent: graph, observer, embedder for queries."""

    graph: DocumentGraph
    observer: GraphObserver
    embedder: Embedder


def _truncate(s: str, max_len: int = LOG_CONTENT_MAX_LEN) -> str:
    if len(s) <= max_len:
        return s
    return s[:max_len] + f'... [truncated, total {len(s)} chars]'


def build_interleaved_trajectory(
    tool_trajectory: list[dict[str, Any]],
    messages: list[ModelRequest | ModelResponse],
) -> list[dict[str, Any]]:
    """Interleave LLM text (from message history) with tool steps for viewer display.

    Walks model responses in order; for each TextPart emits a step
    { type: 'llm_text', content: str }; for each ToolCallPart appends the next
    tool step from tool_trajectory. Empty text parts are skipped.
    """
    out: list[dict[str, Any]] = []
    tool_index = 0
    for msg in messages:
        if not isinstance(msg, ModelResponse):
            continue
        for part in msg.parts:
            if isinstance(part, TextPart):
                content = (part.content or '').strip()
                if content:
                    out.append({'type': 'llm_text', 'content': content})
            elif isinstance(part, ToolCallPart):
                if tool_index < len(tool_trajectory):
                    out.append(dict(tool_trajectory[tool_index]))
                    tool_index += 1
    return out


def format_message_history(
    messages: list[ModelRequest | ModelResponse],
    *,
    max_content_len: int = LOG_CONTENT_MAX_LEN,
) -> str:
    """Format message history for logging: requests, responses, tool calls, tool returns."""
    lines: list[str] = []
    for i, msg in enumerate(messages):
        if isinstance(msg, ModelRequest):
            lines.append(f'--- Message {i + 1}: Request ---')
            for part in msg.parts:
                if isinstance(part, UserPromptPart):
                    raw = part.content
                    content = _truncate(
                        raw if isinstance(raw, str) else str(raw),
                        max_content_len,
                    )
                    lines.append(f'  [user] {content}')
                elif isinstance(part, ToolReturnPart):
                    content = (
                        part.content
                        if isinstance(part.content, str)
                        else str(part.content)[:max_content_len]
                    )
                    content = _truncate(content, max_content_len)
                    lines.append(f'  [tool_return {part.tool_name!r}] {content}')
                else:
                    lines.append(f'  [part {type(part).__name__}]')
        elif isinstance(msg, ModelResponse):
            lines.append(f'--- Message {i + 1}: Response ---')
            for part in msg.parts:
                if isinstance(part, TextPart):
                    content = _truncate(part.content or '', max_content_len)
                    lines.append(f'  [text] {content}')
                elif isinstance(part, ToolCallPart):
                    args_str = str(part.args)[:500] if part.args else '()'
                    lines.append(f'  [tool_call {part.tool_name!r}] args={args_str}')
                else:
                    lines.append(f'  [part {type(part).__name__}]')
        else:
            lines.append(f'--- Message {i + 1}: {type(msg).__name__} ---')
    return '\n'.join(lines) if lines else '(no messages)'


def create_azure_model(
    deployment: str,
    *,
    endpoint: str | None = None,
    api_key: str | None = None,
    api_version: str | None = None,
) -> Model:
    """Create a pydantic-ai model backed by Azure OpenAI.

    Uses the deployment name you provide. Credentials and endpoint can be passed
    explicitly or read from the environment:

    - AZURE_OPENAI_ENDPOINT (e.g. https://your-resource.openai.azure.com/)
    - AZURE_OPENAI_API_KEY
    - OPENAI_API_VERSION (optional; Azure may use a default)

    Returns a model instance suitable for create_agent(model=...).
    """
    kwargs: dict[str, Any] = {'azure_deployment': deployment}
    if endpoint is not None:
        kwargs['azure_endpoint'] = endpoint
    if api_key is not None:
        kwargs['api_key'] = api_key
    if api_version is not None:
        kwargs['api_version'] = api_version
    client = AsyncAzureOpenAI(**kwargs)
    provider = OpenAIProvider(openai_client=client)
    return OpenAIChatModel(deployment, provider=provider)


def create_agent(model: Model) -> Agent[AgentDeps, str]:
    """Create the document-graph agent with two tools: semantic_retrieve and read_nodes."""
    agent = Agent[AgentDeps, str](
        model,
        deps_type=AgentDeps,
        output_type=str,
        system_prompt=(
            'You answer the user by querying a graph of markdown documents. Two tools: '
            'semantic_retrieve (find nodes by meaning) and read_nodes (read nodes by id).\n\n'
            '- read_nodes: pass node ids to read their full content. Prefer this when you already '
            'have node ids from previous results that seem helpful—read those nodes first. Results '
            "include each node's content and linked_node_ids (more node ids you can pass to "
            'read_nodes). Use read_nodes to go deeper from what you already have.\n'
            '- semantic_retrieve: pass one or more natural-language queries (full question or '
            'phrase per topic). Use when you need to jump to a distant part of the documentation. '
            'Each query should target one task or topic; pass multiple queries for multiple tasks '
            'instead of one combined query. Do not call semantic_retrieve again if nodes you '
            'already have seem relevant; read those with read_nodes instead. Results list node id, '
            'label, score, content snippet, and linked_node_ids.\n\n'
            'After each tool call, reason: (1) What did this add? (2) Is it enough to answer? '
            '(3) If not, do I need more from nearby (read_nodes) or a jump elsewhere '
            '(semantic_retrieve)? Then call read_nodes for more depth or semantic_retrieve for a '
            'jump, or give your final answer. Combine results and report which documents you used.'
        ),
    )

    @agent.tool
    async def semantic_retrieve(
        ctx: RunContext[AgentDeps],
        queries: list[str],
        top_k: int = 3,
    ) -> str:
        """Find nodes by semantic similarity (embedding-based; max 3 per call).

        Use when you need to jump to a distant part of the documentation (new topic,
        different area). Do not use again if you already have relevant node ids—read
        those with read_nodes instead.

        One query per subtask: if the user asked about several things (e.g. install,
        run first query, understand graph), pass one focused query per thing—e.g.
        ["how to install", "run first query", "how the graph is built"]. Do not
        combine all tasks into one query like "install run first query understand graph".

        Args:
            queries: One or more natural-language query strings. Each query should
                target one task or topic (one question or phrase). E.g. "How do I
                install?" or "Documents about API authentication"—not a concatenation
                of multiple tasks.
            top_k: Max nodes to return per query. Capped at 3. Defaults to 3.

        Returns:
            Matching nodes: id, label, score, content snippet, linked_node_ids,
            and (for linked nodes not yet visited) their summaries.
        """
        top_k = min(max(1, top_k), 3)
        logger.debug('tool call: semantic_retrieve(queries=%r, top_k=%r)', queries, top_k)
        graph = ctx.deps.graph
        obs = ctx.deps.observer
        embedder = ctx.deps.embedder
        seen = obs.seen_node_ids()

        def embed_fn(texts: list[str]) -> list[list[float]]:
            return embedder(texts)

        results = graph.retrieve_by_embedding(queries, top_k=top_k, embed_fn=embed_fn)
        # Only return nodes not already retrieved or read this run
        results_new = [
            (node, score, edges) for node, score, edges in results if node.id not in seen
        ]
        if not results_new:
            return (
                'All matching nodes were already retrieved or read in this run. '
                'Try a different query to find new documents, or use read_nodes with '
                'linked_node_ids from previous results.'
            )
        obs.record_semantic_retrieve([node.id for node, _s, _e in results_new])
        seen_after = obs.seen_node_ids()  # includes nodes we just retrieved
        parts: list[str] = []
        for node, score, edges in results_new:
            parts.append(f'[id={node.id!r} label={node.label!r} score={score:.3f}]')
            if node.summary:
                parts.append(f'  summary: {node.summary}')
            parts.append(f'  content: {node.content}')
            linked = sorted({tgt for src, tgt, _ in edges if src == node.id})
            if linked:
                parts.append(f'  linked_node_ids: {linked}')
                # Summaries only for linked nodes not yet visited (skip seen)
                for linked_id in linked:
                    if linked_id in seen_after:
                        continue
                    linked_node = graph.get_node(linked_id)
                    if linked_node and linked_node.summary:
                        parts.append(f'  linked {linked_id!r} summary: {linked_node.summary}')
        result_str = '\n'.join(parts)
        logger.debug('tool result: semantic_retrieve -> %s', _truncate(result_str))
        return result_str

    @agent.tool
    async def read_nodes(
        ctx: RunContext[AgentDeps],
        node_ids: list[str],
    ) -> str:
        """Read full content of nodes by id.

        Prefer this when you already have node ids from previous results that seem
        helpful—read those first instead of calling semantic_retrieve again. Use
        semantic_retrieve only when you need to jump to a distant part of the
        information space (new topic). Pick one or a few node ids per call; call
        again to read more.

        Args:
            node_ids: Node ids to read (from semantic_retrieve or linked_node_ids).
                E.g. ["getting-started.md", "concepts.md"].

        Returns:
            Each node's id, label, content snippet, linked_node_ids, and (for
            linked nodes not already read) their summaries. Use read_nodes on
            linked_node_ids to go deeper.
        """
        logger.debug('tool call: read_nodes(node_ids=%r)', node_ids)
        graph = ctx.deps.graph
        obs = ctx.deps.observer
        seen = obs.seen_node_ids()
        unseen = [nid for nid in node_ids if nid not in seen]
        if not unseen:
            already = ', '.join(repr(nid) for nid in node_ids[:10])
            if len(node_ids) > 10:
                already += f', ... ({len(node_ids)} total)'
            return (
                f'All these nodes were already read in this run: {already}. '
                'Use different node ids (e.g. from linked_node_ids) or semantic_retrieve '
                'to find new documents.'
            )
        nodes = graph.get_nodes_by_ids(unseen)
        obs.record_read_nodes([n.id for n in nodes])
        seen_after = obs.seen_node_ids()  # includes nodes we just read
        parts: list[str] = [f'Read {len(nodes)} nodes.']
        if len(unseen) < len(node_ids):
            skipped = [nid for nid in node_ids if nid in seen]
            parts.append(f'  (Skipped already read: {skipped})')
        for node in nodes:
            parts.append(f'  [id={node.id!r} label={node.label!r}]')
            parts.append(node.content[:400] + '...' if len(node.content) > 400 else node.content)
            neighbors = graph.get_neighbors(node.id)
            if neighbors:
                linked = [tgt for tgt, _ in neighbors]
                parts.append(f'  linked_node_ids: {linked}')
                # Summaries only for linked nodes not already read (skip seen)
                for linked_id in linked:
                    if linked_id in seen_after:
                        continue
                    linked_node = graph.get_node(linked_id)
                    if linked_node and linked_node.summary:
                        parts.append(f'  linked {linked_id!r} summary: {linked_node.summary}')
        result_str = '\n'.join(parts)
        logger.debug('tool result: read_nodes -> %s', _truncate(result_str))
        return result_str

    return agent
