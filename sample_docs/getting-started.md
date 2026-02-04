# Getting Started

This guide walks you through installing the tool and running your first query.

## Prerequisites

- [uv](https://docs.astral.sh/uv/) for Python dependency management.
- Azure OpenAI credentials (endpoint, API key, deployment) in a `.env` file.

## Install

```bash
uv sync
```

## Run with sample docs

Use the included sample markdown folder to build a graph and start the viewer:

```bash
uv run age --docs sample_docs
```

See the [index](index.md) for the full doc map and [[concepts]] for how the graph is built.

## Next steps

- Read [Concepts](concepts.md) to understand nodes, edges, and embeddings.
- Try the [Quickstart](examples/quickstart.md) example.
