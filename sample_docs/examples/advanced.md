# Advanced usage

Tips for larger doc sets and custom workflows.

## Pre-building the graph

For large folders, build the graph once and reuse it: `uv run age build /path/to/markdown --output my_graph.json` then `uv run age --graph my_graph.json`.

## Linking style

Use both markdown and wiki links so the graph is well connected. See [Concepts](../concepts.md) for how links become edges.
