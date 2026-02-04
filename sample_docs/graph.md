# Graph structure

The graph is a directed multigraph of markdown documents.

## Nodes

- **id**: Relative path with forward slashes (e.g. `concepts.md`, `examples/quickstart.md`).
- **label**: First `#` heading in the file, or the filename stem.
- **content**: Full markdown text (truncated to a max length).
- **embedding**: Vector for semantic search.

## Edges

Each edge has:

- **source_id**, **target_id**: Node ids.
- **link_text**: Optional text from the link (e.g. the `[text](url)` part).

Links are parsed from:

1. Markdown links: `[label](path/to/file.md)` → edge with `link_text = "label"`.
2. Wiki links: `[[target]]` or `[[target|label]]` → edge; target is resolved to a `.md` file under the docs folder.

## Building the graph

From the CLI:

```bash
uv run age build sample_docs --output graph.json
uv run age --graph graph.json
```

Related: [Concepts](concepts.md), [API](api.md).
