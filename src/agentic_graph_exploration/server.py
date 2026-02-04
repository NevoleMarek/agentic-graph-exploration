"""FastAPI server: two-pane viewer, /graph, /events SSE (run_start, run_end with trajectory)."""

from __future__ import annotations

import asyncio
import json
import queue
import urllib.request
from collections.abc import AsyncIterator
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from sse_starlette.sse import EventSourceResponse

from agentic_graph_exploration.graph import DocumentGraph

CYTOSCAPE_CDN = 'https://cdn.jsdelivr.net/npm/cytoscape@3.28.1/dist/cytoscape.min.js'
_cached_cytoscape: bytes | None = None


def create_app(
    graph: DocumentGraph,
    event_queue: queue.Queue[dict[str, Any]],
) -> FastAPI:
    """Create FastAPI app with GET /, GET /graph, GET /events (SSE)."""

    app = FastAPI(title='Agentic Graph Explorer')

    @app.get('/', response_class=HTMLResponse)
    def index() -> str:
        return _viewer_html()

    @app.get('/graph')
    def get_graph() -> JSONResponse:
        return JSONResponse(content=graph.to_json_serializable())

    @app.get('/vendor/cytoscape.min.js')
    def get_cytoscape() -> Response:
        """Serve Cytoscape.js from CDN (cached) so pywebview loads it same-origin."""
        global _cached_cytoscape
        if _cached_cytoscape is None:
            with urllib.request.urlopen(CYTOSCAPE_CDN, timeout=30) as r:
                _cached_cytoscape = r.read()
        return Response(
            content=_cached_cytoscape,
            media_type='application/javascript',
        )

    async def event_generator(request: Request) -> AsyncIterator[dict[str, Any]]:
        while True:
            if await request.is_disconnected():
                break
            try:
                event = event_queue.get_nowait()
                yield {'data': json.dumps(event)}
            except queue.Empty:
                await asyncio.sleep(0.5)
                yield {'data': json.dumps({'type': 'ping'})}
            except asyncio.CancelledError:
                break

    @app.get('/events')
    def events(request: Request) -> EventSourceResponse:
        return EventSourceResponse(event_generator(request))

    return app


def _viewer_html() -> str:
    """Two-pane viewer: graph (left) via Cytoscape.js; text (right) node content + agent context."""
    return r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Graph Viewer</title>
  <style>
    *, *::before, *::after { box-sizing: border-box; }
    body { margin: 0; font-family: system-ui, sans-serif; font-size: 14px; }
    .app { display: flex; height: 100vh; overflow: hidden; }
    .left { flex: 1; min-width: 0; display: flex; flex-direction: column; border-right: 1px solid #ddd; }
    .toolbar { flex-shrink: 0; padding: 8px 12px; display: flex; align-items: center; gap: 12px; border-bottom: 1px solid #ddd; background: #f8f8f8; }
    .toolbar button { padding: 6px 14px; cursor: pointer; border: 1px solid #ccc; border-radius: 4px; background: #fff; }
    .toolbar button:disabled { opacity: 0.6; cursor: not-allowed; }
    .toolbar button:not(:disabled):hover { background: #f0f0f0; }
    .toolbar .step-info { font-size: 13px; color: #555; }
    .graph-wrap { flex: 1; min-height: 300px; background: #fafafa; position: relative; }
    #cy { position: absolute; left: 0; top: 0; right: 0; bottom: 0; }
    .graph-wrap .message { position: absolute; inset: 0; display: flex; align-items: center; justify-content: center; padding: 24px; color: #666; text-align: center; }
    .graph-wrap .message.error { color: #c00; }
    .right { width: 380px; flex-shrink: 0; display: flex; flex-direction: column; border-left: 1px solid #ddd; background: #fff; }
    .right .panel { flex: 1; min-height: 0; display: flex; flex-direction: column; border-bottom: 1px solid #eee; }
    .right .panel:last-child { border-bottom: none; }
    .right .panel h3 { margin: 0; padding: 10px 12px; font-size: 13px; font-weight: 600; border-bottom: 1px solid #eee; background: #f8f8f8; }
    .right .panel .body { flex: 1; overflow: auto; padding: 12px; white-space: pre-wrap; word-break: break-word; font-size: 13px; line-height: 1.4; }
    .right .panel .body.placeholder { color: #888; }
  </style>
</head>
<body>
  <div class="app">
    <div class="left">
      <div class="toolbar">
        <button type="button" id="prev" disabled>Previous</button>
        <button type="button" id="next" disabled>Next</button>
        <span class="step-info" id="step-info">No trajectory</span>
      </div>
      <div class="graph-wrap" id="graph">
        <div class="message" id="graph-message">Loading graph…</div>
        <div id="cy" style="display:none;"></div>
      </div>
    </div>
    <div class="right">
      <div class="panel">
        <h3 id="node-title">Node content</h3>
        <div id="node-content" class="body placeholder">Click a node to view its content.</div>
      </div>
      <div class="panel">
        <h3 id="context-title">Agent context at this step</h3>
        <div id="context-content" class="body placeholder">No trajectory. Run a query to see context.</div>
      </div>
    </div>
  </div>
  <script>
(function() {
  var graphWrap = document.getElementById('graph');
  var graphMessage = document.getElementById('graph-message');
  var cyEl = document.getElementById('cy');
  var nodeTitle = document.getElementById('node-title');
  var nodeContent = document.getElementById('node-content');
  var contextContent = document.getElementById('context-content');
  var prevBtn = document.getElementById('prev');
  var nextBtn = document.getElementById('next');
  var stepInfo = document.getElementById('step-info');

  var graphData = null;
  var cy = null;
  var trajectory = [];
  var currentStep = 0;

  function setMessage(text, isError) {
    graphMessage.textContent = text;
    graphMessage.className = 'message' + (isError ? ' error' : '');
    graphMessage.style.display = 'block';
    cyEl.style.display = 'none';
  }

  function cumulativesUpTo(step) {
    var semanticIds = {};
    var followIds = {};
    var followEdges = {};
    for (var i = 0; i < step && i < trajectory.length; i++) {
      var e = trajectory[i];
      if (e.type === 'llm_text') continue;
      if (e.type === 'semantic_retrieve' && e.node_ids) e.node_ids.forEach(function(id) { semanticIds[id] = true; });
      if ((e.type === 'read_nodes' || e.type === 'follow_edges') && e.node_ids) {
        e.node_ids.forEach(function(id) { followIds[id] = true; });
        if (e.type === 'follow_edges' && e.edges) e.edges.forEach(function(p) { followEdges[(p[0]||'')+'->'+(p[1]||'')] = true; });
      }
    }
    return { semanticIds: semanticIds, followIds: followIds, followEdges: followEdges };
  }

  var PREVIEW_LEN = 180;
  function nodePreview(id) {
    if (!graphData || !graphData.nodes) return null;
    var n = graphData.nodes.find(function(x) { return x.id === id; });
    if (!n) return null;
    var raw = (n.content || '').trim();
    var snippet = raw.slice(0, PREVIEW_LEN);
    return { label: n.label || n.id, snippet: snippet, truncated: raw.length > PREVIEW_LEN };
  }

  function formatContext(step) {
    if (trajectory.length === 0) return 'No trajectory. Run a query to see context.';
    if (step <= 0) return 'Before first step (use Next to advance).';
    var lines = [];
    for (var i = 0; i < step && i < trajectory.length; i++) {
      var e = trajectory[i], num = i + 1;
      if (e.type === 'llm_text') {
        lines.push('Step ' + num + ': LLM');
        lines.push((e.content || '').trim());
      } else if (e.type === 'semantic_retrieve' && e.node_ids) {
        lines.push('Step ' + num + ': semantic_retrieve');
        (e.node_ids || []).forEach(function(id) {
          var info = nodePreview(id);
          if (info) {
            lines.push('  \u2022 ' + info.label + ' (' + id + ')');
            if (info.snippet) lines.push('    ' + info.snippet.replace(/\n/g, ' ').trim() + (info.truncated ? '...' : ''));
          } else lines.push('  \u2022 ' + id);
        });
        if (!e.node_ids || e.node_ids.length === 0) lines.push('  (no nodes)');
      } else if (e.type === 'read_nodes' || e.type === 'follow_edges') {
        lines.push('Step ' + num + ': ' + (e.type === 'read_nodes' ? 'read_nodes' : 'follow_edges'));
        if (e.type === 'follow_edges' && e.edges && e.edges.length) lines.push('  edges: ' + e.edges.map(function(p) { return (p[0]||'') + ' \u2192 ' + (p[1]||''); }).join(', '));
        (e.node_ids || []).forEach(function(id) {
          var info = nodePreview(id);
          if (info) {
            lines.push('  \u2022 ' + info.label + ' (' + id + ')');
            if (info.snippet) lines.push('    ' + info.snippet.replace(/\n/g, ' ').trim() + (info.truncated ? '...' : ''));
          } else lines.push('  \u2022 ' + id);
        });
        if (!e.node_ids || e.node_ids.length === 0) lines.push('  (no nodes)');
      }
      lines.push('');
    }
    return lines.join('\n').trim();
  }

  function applyHighlights() {
    if (!cy) return;
    var c = cumulativesUpTo(currentStep);
    cy.elements().removeClass('retrieved followed');
    cy.nodes().forEach(function(node) {
      var id = node.id();
      if (c.followIds[id]) node.addClass('followed');
      else if (c.semanticIds[id]) node.addClass('retrieved');
    });
    cy.edges().forEach(function(edge) {
      var key = edge.source().id() + '->' + edge.target().id();
      if (c.followEdges[key]) edge.addClass('followed');
    });
  }

  function updateStepUI() {
    var n = trajectory.length;
    currentStep = Math.max(0, Math.min(currentStep, n));
    prevBtn.disabled = n === 0 || currentStep <= 0;
    nextBtn.disabled = n === 0 || currentStep >= n;
    stepInfo.textContent = n ? 'Step ' + currentStep + ' / ' + n : 'No trajectory';
    contextContent.textContent = formatContext(currentStep);
    contextContent.className = 'body' + (trajectory.length === 0 ? ' placeholder' : '');
    applyHighlights();
  }

  function initGraph(data) {
    graphData = data;
    var nodes = data.nodes || [];
    var edges = data.edges || [];
    if (nodes.length === 0) { setMessage('Graph has no nodes.', false); return; }
    var elements = [];
    nodes.forEach(function(n) { elements.push({ data: { id: n.id, label: (n.label || n.id).slice(0, 20) } }); });
    edges.forEach(function(e, i) {
      if (nodes.some(function(n){ return n.id === e.source_id; }) && nodes.some(function(n){ return n.id === e.target_id; }))
        elements.push({ data: { id: 'e' + i, source: e.source_id, target: e.target_id } });
    });
    cy = cytoscape({
      container: cyEl,
      elements: elements,
      style: [
        { selector: 'node', style: { 'background-color': '#97c2fc', 'label': 'data(label)', 'font-size': '11px', 'text-valign': 'bottom', 'text-margin-y': 4 } },
        { selector: 'node.retrieved', style: { 'background-color': '#f7b731' } },
        { selector: 'node.followed', style: { 'background-color': '#2ecc71' } },
        { selector: 'edge', style: { 'width': 1.5, 'line-color': '#b0b0b0', 'target-arrow-color': '#b0b0b0', 'curve-style': 'bezier' } },
        { selector: 'edge.followed', style: { 'line-color': '#ee5a24', 'target-arrow-color': '#ee5a24' } }
      ],
      layout: { name: 'cose', nodeOverlap: 20, nodeRepulsion: 8000, idealEdgeLength: 80, animate: false },
      minZoom: 0.2,
      maxZoom: 4,
      wheelSensitivity: 0.3
    });
    cy.on('tap', 'node', function(ev) {
      var id = ev.target.id();
      var n = (graphData.nodes || []).find(function(x) { return x.id === id; });
      if (n) { nodeTitle.textContent = n.label || n.id; nodeContent.textContent = n.content || ''; nodeContent.className = 'body'; }
    });
    graphMessage.style.display = 'none';
    cyEl.style.display = 'block';
    applyHighlights();
  }

  function connectSSE() {
    var es = new EventSource('/events');
    es.onmessage = function(ev) {
      try {
        var event = JSON.parse(ev.data);
        if (event.type === 'ping') return;
        if (event.type === 'run_start') { trajectory = []; currentStep = 0; updateStepUI(); return; }
        if (event.type === 'trajectory_step') {
          if (event.step) { trajectory.push(event.step); currentStep = trajectory.length; updateStepUI(); }
          return;
        }
        if (event.type === 'run_end') { trajectory = event.trajectory || trajectory; currentStep = trajectory.length; updateStepUI(); return; }
      } catch (err) {}
    };
    es.onerror = function() { setTimeout(connectSSE, 2000); };
  }

  prevBtn.addEventListener('click', function() { currentStep--; updateStepUI(); });
  nextBtn.addEventListener('click', function() { currentStep++; updateStepUI(); });

  function run() {
    if (typeof cytoscape === 'undefined') {
      setMessage('Could not load graph library.', true);
      connectSSE();
      return;
    }
    fetch('/graph')
      .then(function(r) { if (!r.ok) throw new Error('Failed to load graph: ' + r.status); return r.json(); })
      .then(function(data) {
        if (!data.nodes || !Array.isArray(data.nodes)) throw new Error('Invalid graph: missing nodes');
        if (!data.edges) data.edges = [];
        initGraph(data);
        connectSSE();
      })
      .catch(function(err) { setMessage('Error: ' + (err.message || String(err)), true); connectSSE(); });
  }
  var s = document.createElement('script');
  s.src = '/vendor/cytoscape.min.js';
  s.onload = run;
  s.onerror = function() { setMessage('Could not load graph library.', true); connectSSE(); };
  document.body.appendChild(s);
})();
  </script>
</body>
</html>"""
