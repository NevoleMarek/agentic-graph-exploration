# Concepts

This page explains the main concepts: the document graph, embeddings, and traversal.

## Document graph

The **graph** is built from a folder of markdown files. Each file becomes a **node**; links between files become **edges**.

- **Nodes**: One per `.md` file. The node id is the file path (e.g. `index.md`, `examples/quickstart.md`).
- **Edges**: Created from markdown links `[text](path.md)` and wiki-style links `[[target]]` or `[[target|label]]`.

See [Graph structure](graph.md) for more detail. Back to [Index](index.md).

## Embeddings

Each document’s content is embedded with a sentence-transformers model (or similar). The agent uses these embeddings for **semantic retrieval**: finding nodes whose content is similar to a query.

## Traversal

The agent can also **follow edges** from a node: outgoing, incoming, or both. This is used to explore the graph step by step.

- [API Reference](api.md) – JSON format for graph and events.
- [Advanced usage](examples/advanced.md) – Tips and patterns.
