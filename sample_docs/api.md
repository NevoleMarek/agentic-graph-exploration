# API Reference

The server exposes a small HTTP API for the graph viewer.

## Endpoints

### GET /

Returns the HTML viewer (graph pane + text pane, SSE for events).

### GET /graph

Returns the current graph as JSON:

```json
{
  "nodes": [
    { "id": "index.md", "label": "Documentation Index", "content": "...", "embedding": [...] }
  ],
  "edges": [
    { "source_id": "index.md", "target_id": "getting-started.md", "link_text": "Getting Started" }
  ]
}
```

### GET /events

Server-Sent Events stream. Event types:

- `run_start` – A new agent run started; trajectory is cleared.
- `run_end` – Run finished; payload includes `trajectory` (list of `node_accessed` / `edge_traversed`).
- `node_accessed` – Single event during streaming (optional).
- `edge_traversed` – Single event during streaming (optional).
- `ping` – Keepalive.

See [Graph structure](graph.md) for node/edge semantics. Back to [Index](index.md).
