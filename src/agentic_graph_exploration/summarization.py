"""Summarization service: summarize each graph node via LLM and attach to the graph."""

from __future__ import annotations

import asyncio
import logging
import os

from openai import AsyncAzureOpenAI

from agentic_graph_exploration.graph import DocumentGraph

logger = logging.getLogger(__name__)

DEFAULT_MAX_SUMMARY_CHARS = 400
SUMMARIZE_SYSTEM = (
    'Summarize the following document in 2-4 concise sentences. '
    'Return only the summary text, no preamble or labels.'
)


async def _summarize_one(
    content: str,
    label: str,
    *,
    client: AsyncAzureOpenAI,
    deployment: str,
) -> tuple[str, str | None]:
    """Call Azure OpenAI to summarize a single document. Returns (summary_text, finish_reason)."""
    user_content = f'Title: {label}\n\n{content}'
    kwargs: dict = {
        'model': deployment,
        'messages': [
            {'role': 'system', 'content': SUMMARIZE_SYSTEM},
            {'role': 'user', 'content': user_content},
        ],
    }
    # Prefer max_completion_tokens for newer API; fall back to max_tokens
    try:
        response = await client.chat.completions.create(**kwargs)
    except TypeError:
        response = await client.chat.completions.create(**kwargs)
    choice = response.choices[0] if response.choices else None
    text = (choice.message.content or '').strip() if choice else ''
    finish_reason = getattr(choice, 'finish_reason', None) if choice else None
    return (text, finish_reason)


async def summarize_graph_async(
    graph: DocumentGraph,
    *,
    deployment: str,
    endpoint: str | None = None,
    api_key: str | None = None,
    api_version: str | None = None,
    max_summary_chars: int = DEFAULT_MAX_SUMMARY_CHARS,
) -> None:
    """
    Summarize each node's content via Azure OpenAI and set node.summary.
    Mutates the graph in place. Uses env vars if endpoint/api_key/api_version not passed.
    """
    endpoint = endpoint or os.environ.get('AZURE_OPENAI_ENDPOINT')
    api_key = api_key or os.environ.get('AZURE_OPENAI_API_KEY')
    api_version = api_version or os.environ.get('OPENAI_API_VERSION')
    if not endpoint or not api_key:
        raise ValueError(
            'Azure OpenAI required for summarization. Set AZURE_OPENAI_ENDPOINT and '
            'AZURE_OPENAI_API_KEY, or pass endpoint= and api_key=.'
        )
    kwargs: dict = {'azure_endpoint': endpoint, 'api_key': api_key}
    if api_version:
        kwargs['api_version'] = api_version
    client = AsyncAzureOpenAI(**kwargs)
    nodes = graph.nodes()
    total = len(nodes)
    logger.info(
        'Summarization starting: %d nodes, deployment=%s, max_summary_chars=%d',
        total,
        deployment,
        max_summary_chars,
    )

    for i, node in enumerate(nodes, start=1):
        content = node.content[:12_000]  # cap input length
        try:
            summary, finish_reason = await _summarize_one(
                content,
                node.label,
                client=client,
                deployment=deployment,
            )
            node.summary = summary[:max_summary_chars] if summary else None
            if not summary:
                logger.warning(
                    'Empty summary for node %r (finish_reason=%s); '
                    'possible content filter or length limit',
                    node.id,
                    finish_reason or 'unknown',
                )
            else:
                logger.debug(
                    'Summarized %d/%d %r: %.80s%s',
                    i,
                    total,
                    node.id,
                    summary,
                    '...' if len(summary) > 80 else '',
                )
        except Exception as e:
            logger.exception('Summarization failed for node %r: %s', node.id, e)
            raise

    logger.info('Summarization finished: %d nodes', total)


def summarize_graph_sync(
    graph: DocumentGraph,
    *,
    deployment: str,
    endpoint: str | None = None,
    api_key: str | None = None,
    api_version: str | None = None,
    max_summary_chars: int = DEFAULT_MAX_SUMMARY_CHARS,
) -> None:
    """Synchronous wrapper: run summarize_graph_async via asyncio.run."""
    asyncio.run(
        summarize_graph_async(
            graph,
            deployment=deployment,
            endpoint=endpoint,
            api_key=api_key,
            api_version=api_version,
            max_summary_chars=max_summary_chars,
        )
    )
