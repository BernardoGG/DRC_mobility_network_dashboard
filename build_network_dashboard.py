#!/usr/bin/env python3
"""Build a standalone health-zone network shortest-path dashboard HTML.

Layers (edge weights from square matrices):
  - Flowminder inflow / outflow  — greater weight ⇒ lower friction
  - OSRM road distance / travel time — greater weight ⇒ higher friction
    (visualised & searched as a k-nearest-neighbour graph; dense matrices
    are otherwise a near-complete graph where the shortest path is trivial)

Shortest-path methods exposed in the UI: Dijkstra and A* (haversine heuristic).

Effective distance (D_eff) mode follows Brockmann & Helbing (Science 2013):
  edge d_eff(n→m) = 1 − ln(P_mn), where P_mn is the fraction of travellers
  leaving origin n that go to destination m. Path D_eff is the sum of edge
  d_eff along the Dijkstra shortest path on that metric.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
from shapely.geometry import mapping, shape

ROOT = Path(__file__).resolve().parent


def _resolve_data_root() -> Path:
    """Locate BDBV2026-Data: env override, nested checkout, or sibling clone."""
    env = os.environ.get("BDBV_DATA_ROOT", "").strip()
    if env:
        path = Path(env).expanduser().resolve()
        if not (path / "build" / "drc_health_zones.geojson").exists():
            raise FileNotFoundError(
                f"BDBV_DATA_ROOT={path} has no build/drc_health_zones.geojson"
            )
        return path
    candidates = (
        ROOT / "BDBV2026-Data",
        ROOT.parent / "BDBV2026-Data",
    )
    for path in candidates:
        if (path / "build" / "drc_health_zones.geojson").exists():
            return path.resolve()
    raise FileNotFoundError(
        "Could not find BDBV2026-Data with build/drc_health_zones.geojson. "
        "Clone it next to this repo, nest it as ./BDBV2026-Data, or set BDBV_DATA_ROOT."
    )


DATA = _resolve_data_root()
GEOJSON = DATA / "build" / "drc_health_zones.geojson"
OUT_HTML = ROOT / "network_healthzone_shortest_path_dashboard.html"
INDEX_HTML = ROOT / "index.html"

MATRIX_SPECS = [
    {
        "id": "fm_inflow",
        "label": "Flowminder inflow (Mar–Apr 2026)",
        "path": DATA
        / "data/flowminder/processed/flowminder__inflow_202604__static.matrix.csv",
        "friction": "inverse",  # greater weight → lower friction
        "graph": "sparse",
        "unit": "persons",
        "color": "#5b86b3",
    },
    {
        "id": "fm_outflow",
        "label": "Flowminder outflow (Mar–Apr 2026)",
        "path": DATA
        / "data/flowminder/processed/flowminder__outflow_202604__static.matrix.csv",
        "friction": "inverse",
        "graph": "sparse",
        "unit": "persons",
        "color": "#b23b2e",
    },
    {
        "id": "osrm_distance",
        "label": "OSRM road distance",
        "path": DATA / "data/osrm/processed/osrm__road_distance__static.matrix.csv",
        "friction": "direct",  # greater weight → higher friction
        "graph": "knn",
        "k": 6,
        "unit": "km",
        "color": "#9b7d4e",
    },
    {
        "id": "osrm_time",
        "label": "OSRM travel time",
        "path": DATA / "data/osrm/processed/osrm__travel_time__static.matrix.csv",
        "friction": "direct",
        "graph": "knn",
        "k": 6,
        "unit": "min",
        "color": "#6a8f4e",
    },
]

SIMPLIFY_TOL = 0.01  # degrees ≈ 1 km; keeps HTML manageable
MAX_EDGES_DRAW = 8000
DEFF_P_FLOOR = 1e-15  # avoid ln(0) when a positive flow is tiny relative to outflow


def _load_matrix(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    df.index = df.index.astype(str).str.strip()
    df.columns = df.columns.astype(str).str.strip()
    # Align to intersection of row/col labels, preserve order of index
    common = [z for z in df.index if z in df.columns]
    return df.loc[common, common].apply(pd.to_numeric, errors="coerce").fillna(0.0)


def _centroid_lonlat(geom) -> tuple[float, float] | None:
    try:
        c = geom.centroid
        if not math.isfinite(c.x) or not math.isfinite(c.y):
            return None
        return float(c.x), float(c.y)
    except Exception:
        return None


def load_zones() -> tuple[list[dict], dict]:
    """Return simplified FeatureCollection features + centroid lookup by nom."""
    raw = json.loads(GEOJSON.read_text())
    features: list[dict] = []
    centroids: dict[str, tuple[float, float]] = {}
    for feat in raw["features"]:
        props = feat.get("properties") or {}
        nom = str(props.get("nom") or "").strip()
        if not nom:
            continue
        try:
            geom = shape(feat["geometry"])
            if not geom.is_valid:
                geom = geom.buffer(0)
            simple = geom.simplify(SIMPLIFY_TOL, preserve_topology=True)
            lonlat = _centroid_lonlat(simple if not simple.is_empty else geom)
        except Exception:
            continue
        if lonlat is None:
            continue
        centroids[nom] = lonlat
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "nom": nom,
                    "province": props.get("province") or "",
                },
                "geometry": mapping(simple if not simple.is_empty else geom),
            }
        )
    print(f"  zones: {len(features)} polygons, {len(centroids)} centroids")
    return features, centroids


def _edge_list_sparse(mat: np.ndarray) -> list[list[float]]:
    edges: list[list[float]] = []
    n = mat.shape[0]
    for i in range(n):
        row = mat[i]
        js = np.flatnonzero(row > 0)
        for j in js:
            if int(j) == i:
                continue
            edges.append([i, int(j), float(row[j])])
    return edges


def _edge_list_knn(mat: np.ndarray, k: int) -> list[list[float]]:
    edges: list[list[float]] = []
    n = mat.shape[0]
    for i in range(n):
        row = mat[i].copy()
        row[i] = np.inf
        row[row <= 0] = np.inf
        if not np.isfinite(row).any():
            continue
        # smallest finite costs
        order = np.argsort(row)
        taken = 0
        for j in order:
            if not np.isfinite(row[j]):
                break
            edges.append([i, int(j), float(row[j])])
            taken += 1
            if taken >= k:
                break
    return edges


def _effective_distance_edges(
    edges: list[list[float]],
    friction: str,
) -> list[list[float]]:
    """Brockmann–Helbing edge effective distances.

    For each origin n, P_mn is the share of outflow from n that goes to m.
    Flow layers use the matrix weight as the flux; distance/time layers use
    1/weight as a pseudo-flux so nearer links get higher probability.
    d_eff(n→m) = 1 − ln(P_mn).
    """
    outgoing: dict[int, list[tuple[int, float]]] = {}
    for i, j, w in edges:
        ii, jj = int(i), int(j)
        ww = float(w)
        if ii == jj or not (ww > 0) or not math.isfinite(ww):
            continue
        flux = ww if friction == "inverse" else (1.0 / ww)
        if not (flux > 0) or not math.isfinite(flux):
            continue
        outgoing.setdefault(ii, []).append((jj, flux))

    deff: list[list[float]] = []
    for n, nbrs in outgoing.items():
        total = sum(f for _, f in nbrs)
        if not (total > 0):
            continue
        for m, flux in nbrs:
            p = max(flux / total, DEFF_P_FLOOR)
            deff.append([n, m, 1.0 - math.log(p)])
    return deff


def build_layer(spec: dict, centroids: dict[str, tuple[float, float]]) -> dict | None:
    path: Path = spec["path"]
    if not path.exists():
        print(f"  WARNING: missing {path}")
        return None
    df = _load_matrix(path)
    zones = [z for z in df.index if z in centroids]
    if len(zones) < 2:
        print(f"  WARNING: {spec['id']} has <2 zones with centroids")
        return None
    mat = df.loc[zones, zones].to_numpy(dtype=float)
    if spec["graph"] == "knn":
        edges = _edge_list_knn(mat, int(spec.get("k", 6)))
        graph_note = f"{spec.get('k', 6)}-NN graph from dense matrix"
    else:
        edges = _edge_list_sparse(mat)
        graph_note = "observed non-zero flows"
    deff_edges = _effective_distance_edges(edges, spec["friction"])
    # Cap drawing density if needed (keep all for pathfinding via same list)
    draw_edges = edges
    if len(draw_edges) > MAX_EDGES_DRAW:
        # keep strongest edges for display only; pathfinding still uses full edge list
        weights = np.array([e[2] for e in edges])
        if spec["friction"] == "inverse":
            keep_idx = np.argsort(-weights)[:MAX_EDGES_DRAW]
        else:
            keep_idx = np.argsort(weights)[:MAX_EDGES_DRAW]
        draw_set = set(map(int, keep_idx))
        draw_edges = [e for i, e in enumerate(edges) if i in draw_set]
        graph_note += f" (displaying top {MAX_EDGES_DRAW} of {len(edges)} edges)"

    nodes = [
        {
            "nom": z,
            "lon": centroids[z][0],
            "lat": centroids[z][1],
        }
        for z in zones
    ]
    print(
        f"  {spec['id']}: {len(zones)} nodes, {len(edges)} edges, "
        f"{len(deff_edges)} D_eff edges "
        f"({spec['friction']} friction, {graph_note})"
    )
    return {
        "id": spec["id"],
        "label": spec["label"],
        "friction": spec["friction"],
        "unit": spec["unit"],
        "color": spec["color"],
        "graph_note": graph_note,
        "zones": zones,
        "nodes": nodes,
        "edges": edges,
        "draw_edges": draw_edges,
        "deff_edges": deff_edges,
    }


def build_payload() -> dict:
    features, centroids = load_zones()
    layers = []
    for spec in MATRIX_SPECS:
        layer = build_layer(spec, centroids)
        if layer:
            layers.append(layer)
    # Default view: Ituri / Mongbalu area
    return {
        "title": "DRC health-zone network shortest paths",
        "geometry": {"type": "FeatureCollection", "features": features},
        "layers": layers,
        "methods": [
            {"id": "dijkstra", "label": "Dijkstra"},
            {"id": "astar", "label": "A* (haversine heuristic)"},
        ],
        "initial_view": {"lat": 1.6, "lon": 29.8, "zoom": 7},
        "deff_default_top_n": 10,
        "deff_citation": (
            "Brockmann & Helbing, Science 2013 "
            "(10.1126/science.1245200): D_eff = 1 − ln(P)"
        ),
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>DRC health-zone network shortest paths</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<style>
  :root {
    --bg: #141414; --panel: rgba(20,20,20,0.94); --text: #f0ebe3;
    --muted: #aaa; --accent: #9b7d4e; --accent2: #ffd28a; --line: #444;
    --path: #ffae42; --ok: #7cb87c; --deff: #5ec8e8;
  }
  html, body { margin:0; padding:0; height:100%; background:var(--bg); color:var(--text);
    font-family:-apple-system, system-ui, "Segoe UI", Helvetica, Arial, sans-serif; }
  #map { position:absolute; inset:0; }
  .panel {
    position:absolute; z-index:1000; background:var(--panel); color:var(--text);
    padding:12px 14px; border-radius:8px; box-shadow:0 2px 12px rgba(0,0,0,0.45);
    font-size:13px; line-height:1.4; box-sizing:border-box;
  }
  #controls { top:12px; left:12px; width:min(380px, calc(100vw - 24px)); max-height:calc(100vh - 24px); overflow:auto; }
  #legend { bottom:24px; left:12px; max-width:320px; }
  #status { bottom:24px; right:12px; max-width:min(360px, 46vw); font-size:12px; color:var(--muted); }
  h1 { margin:0 0 8px; font-size:16px; font-weight:700; color:var(--accent2); }
  label { display:block; margin-top:8px; font-size:11px; color:var(--muted); }
  select, input, button {
    display:block; width:100%; box-sizing:border-box; margin-top:3px;
    background:#222; color:var(--text); border:1px solid var(--line);
    border-radius:4px; padding:6px 8px; font-size:12px;
  }
  button {
    margin-top:10px; cursor:pointer; background:var(--accent); color:#1a1a1a;
    border:none; font-weight:600;
  }
  button:hover { filter:brightness(1.08); }
  button:disabled { opacity:0.5; cursor:not-allowed; }
  button.secondary { background:#333; color:var(--text); border:1px solid var(--line); }
  .hint { margin-top:8px; font-size:11px; color:var(--muted); }
  .search-wrap { position:relative; }
  .search-results {
    position:absolute; left:0; right:0; top:100%; margin-top:2px; max-height:180px;
    overflow-y:auto; background:#1a1a1a; border:1px solid var(--line); border-radius:4px;
    z-index:1100; box-shadow:0 4px 14px rgba(0,0,0,0.45);
  }
  .search-results[hidden] { display:none !important; }
  .search-option {
    display:block; width:100%; text-align:left; background:transparent; color:var(--text);
    border:none; border-bottom:1px solid #2a2a2a; padding:7px 8px; font-size:12px;
    cursor:pointer; border-radius:0; margin:0;
  }
  .search-option:hover, .search-option.active { background:#2a2a2a; color:var(--accent2); }
  .search-empty { padding:8px; font-size:12px; color:var(--muted); font-style:italic; }
  .methods, .modes { display:flex; gap:6px; margin-top:4px; }
  .methods label.method, .modes label.mode {
    flex:1; margin:0; display:flex; align-items:center; gap:6px; padding:6px 8px;
    border:1px solid var(--line); border-radius:4px; cursor:pointer; color:var(--text); font-size:12px;
  }
  .methods input, .modes input { width:auto; margin:0; }
  .swatch { display:inline-block; width:18px; height:3px; vertical-align:middle; margin-right:6px; background:var(--path); }
  .mode-block[hidden] { display:none !important; }
  #deff-rank-list {
    margin-top:8px; max-height:280px; overflow-y:auto; border:1px solid var(--line);
    border-radius:4px; background:#1a1a1a;
  }
  .deff-rank-item {
    display:flex; justify-content:space-between; gap:8px; width:100%;
    text-align:left; background:transparent; color:var(--text); border:none;
    border-bottom:1px solid #2a2a2a; border-radius:0; margin:0; padding:7px 8px;
    font-size:12px; cursor:pointer; font-weight:400;
  }
  .deff-rank-item:hover { background:#242424; }
  .deff-rank-item.selected { background:#243640; color:var(--deff); }
  .deff-rank-item .rank { color:var(--muted); min-width:1.6em; }
  .deff-rank-item .deff-val { font-variant-numeric:tabular-nums; color:var(--deff); white-space:nowrap; }
  .deff-rank-empty { padding:10px 8px; color:var(--muted); font-size:12px; font-style:italic; }
</style>
</head>
<body>
<div id="map"></div>
<div id="controls" class="panel">
  <h1>Health-zone network paths</h1>

  <label>View mode</label>
  <div class="modes" id="mode-group">
    <label class="mode"><input type="radio" name="view-mode" value="path" checked> Shortest path</label>
    <label class="mode"><input type="radio" name="view-mode" value="deff"> Effective distance</label>
  </div>

  <label for="layer-select">Network layer</label>
  <select id="layer-select"></select>
  <p class="hint" id="layer-note"></p>

  <div id="path-mode-block" class="mode-block">
    <label>Shortest-path method</label>
    <div class="methods" id="method-group"></div>

    <label for="origin-input">Origin health zone</label>
    <div class="search-wrap" id="origin-wrap">
      <input type="search" id="origin-input" autocomplete="off" spellcheck="false" placeholder="Type a health zone name…"/>
      <div id="origin-results" class="search-results" hidden></div>
    </div>

    <label for="dest-input">Destination health zone</label>
    <div class="search-wrap" id="dest-wrap">
      <input type="search" id="dest-input" autocomplete="off" spellcheck="false" placeholder="Type a health zone name…"/>
      <div id="dest-results" class="search-results" hidden></div>
    </div>

    <button type="button" id="compute-btn">Compute shortest distance</button>
    <p class="hint">Flowminder: larger flows lower friction (cost ∝ 1/flow). OSRM: larger distance/time raise friction (cost = weight). OSRM layers use a k-NN network so multi-hop paths are meaningful.</p>
  </div>

  <div id="deff-mode-block" class="mode-block" hidden>
    <label for="deff-origin-input">Origin health zone</label>
    <div class="search-wrap" id="deff-origin-wrap">
      <input type="search" id="deff-origin-input" autocomplete="off" spellcheck="false" placeholder="Type a health zone name…"/>
      <div id="deff-origin-results" class="search-results" hidden></div>
    </div>

    <label for="deff-topn">Highlight top N by D<sub>eff</sub></label>
    <input type="number" id="deff-topn" min="1" max="100" step="1" value="10"/>

    <button type="button" id="deff-compute-btn">Rank closest zones</button>
    <button type="button" id="deff-reset-topn" class="secondary">Reset highlight to top N</button>

    <label>Closest zones (click to toggle highlight)</label>
    <div id="deff-rank-list"><div class="deff-rank-empty">Choose an origin and rank.</div></div>
    <p class="hint" id="deff-cite"></p>
  </div>
</div>
<div id="legend" class="panel">
  <div id="legend-path">
    <div><span class="swatch" style="background:#888;opacity:0.55"></span> Network edges (width ∝ weight)</div>
    <div style="margin-top:4px"><span class="swatch"></span> Shortest-path edges</div>
  </div>
  <div id="legend-deff" hidden>
    <div><span class="swatch" style="background:#888;opacity:0.25"></span> Raw mobility / road edges (subdued)</div>
    <div style="margin-top:4px"><span class="swatch" style="background:#5ec8e8"></span> Highlighted D<sub>eff</sub> paths</div>
  </div>
</div>
<div id="status" class="panel">Select a layer, choose origin &amp; destination, then compute.</div>

<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<script id="payload" type="application/json">__PAYLOAD__</script>
<script>
const PAYLOAD = JSON.parse(document.getElementById("payload").textContent);
const LAYERS = PAYLOAD.layers || [];
const METHODS = PAYLOAD.methods || [];
const view = PAYLOAD.initial_view || {lat:0, lon:25, zoom:5};
const DEFF_DEFAULT_TOP_N = PAYLOAD.deff_default_top_n || 10;

const map = L.map("map").setView([view.lat, view.lon], view.zoom);
L.tileLayer("https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png", {
  attribution: "&copy; OpenStreetMap &copy; CARTO",
  maxZoom: 18,
}).addTo(map);

const geoLayer = L.geoJSON(PAYLOAD.geometry, {
  style: function() {
    return {color:"#666", weight:0.7, fillColor:"#2a2a2a", fillOpacity:0.28};
  },
  onEachFeature: function(feature, layer) {
    const nom = feature.properties.nom;
    layer.bindTooltip(nom, {sticky:true, direction:"top", opacity:0.9});
    layer.on("click", function() {
      if (viewMode === "deff") {
        setDeffOrigin(nom);
        return;
      }
      if (!originNom) setOrigin(nom);
      else if (!destNom) setDest(nom);
      else setOrigin(nom);
    });
  }
}).addTo(map);

const edgeLayer = L.layerGroup().addTo(map);
const pathLayer = L.layerGroup().addTo(map);

const layerSelect = document.getElementById("layer-select");
const layerNote = document.getElementById("layer-note");
const statusEl = document.getElementById("status");
const computeBtn = document.getElementById("compute-btn");
const methodGroup = document.getElementById("method-group");
const pathModeBlock = document.getElementById("path-mode-block");
const deffModeBlock = document.getElementById("deff-mode-block");
const legendPath = document.getElementById("legend-path");
const legendDeff = document.getElementById("legend-deff");
const deffTopNInput = document.getElementById("deff-topn");
const deffComputeBtn = document.getElementById("deff-compute-btn");
const deffResetBtn = document.getElementById("deff-reset-topn");
const deffRankList = document.getElementById("deff-rank-list");
const deffCite = document.getElementById("deff-cite");

deffTopNInput.value = String(DEFF_DEFAULT_TOP_N);
deffCite.textContent = PAYLOAD.deff_citation ||
  "D_eff = 1 − ln(P); path D_eff sums edge distances along the Dijkstra path (Brockmann & Helbing 2013).";

let currentLayer = null;
let originNom = null;
let destNom = null;
let deffOriginNom = null;
let selectedMethod = (METHODS[0] && METHODS[0].id) || "dijkstra";
let viewMode = "path";
let deffRanking = []; // [{nom, deff, hops, path}]
let highlightedDests = new Set();

LAYERS.forEach(function(Lyr, i) {
  const opt = document.createElement("option");
  opt.value = Lyr.id;
  opt.textContent = Lyr.label;
  if (i === 0) opt.selected = true;
  layerSelect.appendChild(opt);
});
METHODS.forEach(function(m, i) {
  const lab = document.createElement("label");
  lab.className = "method";
  lab.innerHTML = '<input type="radio" name="sp-method" value="' + m.id + '"' +
    (i === 0 ? " checked" : "") + "> " + m.label;
  methodGroup.appendChild(lab);
});
methodGroup.addEventListener("change", function(e) {
  if (e.target && e.target.name === "sp-method") selectedMethod = e.target.value;
});
document.getElementById("mode-group").addEventListener("change", function(e) {
  if (e.target && e.target.name === "view-mode") setViewMode(e.target.value);
});

function getLayer(id) {
  return LAYERS.find(function(L) { return L.id === id; }) || null;
}

function esc(s) {
  return String(s == null ? "" : s)
    .replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;")
    .replace(/"/g,"&quot;");
}

function zoneIndex(layer) {
  const mapIdx = {};
  (layer.zones || []).forEach(function(z, i) { mapIdx[z] = i; });
  return mapIdx;
}

function haversineKm(a, b) {
  const R = 6371;
  const toRad = Math.PI / 180;
  const dLat = (b.lat - a.lat) * toRad;
  const dLon = (b.lon - a.lon) * toRad;
  const lat1 = a.lat * toRad, lat2 = b.lat * toRad;
  const h = Math.sin(dLat/2)**2 + Math.cos(lat1)*Math.cos(lat2)*Math.sin(dLon/2)**2;
  return 2 * R * Math.asin(Math.min(1, Math.sqrt(h)));
}

function edgeCost(layer, weight) {
  const w = Number(weight);
  if (!(w > 0) || !isFinite(w)) return Infinity;
  if (layer.friction === "inverse") return 1 / w;
  return w;
}

function buildAdjacency(layer, edgeList, costFn) {
  const n = layer.zones.length;
  const adj = Array.from({length: n}, function() { return []; });
  const costs = new Map();
  (edgeList || []).forEach(function(e) {
    const i = e[0], j = e[1], w = e[2];
    const c = costFn(w);
    if (!isFinite(c)) return;
    adj[i].push(j);
    costs.set(i + ">" + j, {cost: c, weight: w});
  });
  return {adj: adj, costs: costs};
}

function runDijkstra(layer, edgeList, costFn, originIdx, destIdx, method) {
  const n = layer.zones.length;
  if (originIdx == null || originIdx < 0 || originIdx >= n) return null;
  const {adj, costs} = buildAdjacency(layer, edgeList, costFn);
  const nodes = layer.nodes;
  const dist = new Float64Array(n);
  const prev = new Int32Array(n);
  const prevEdgeW = new Float64Array(n);
  dist.fill(Infinity);
  prev.fill(-1);
  dist[originIdx] = 0;

  function heuristic(i) {
    if (method !== "astar" || destIdx == null || destIdx < 0) return 0;
    const km = haversineKm(nodes[i], nodes[destIdx]);
    if (layer.friction === "direct") {
      return layer.unit === "min" ? km * 0.5 : km;
    }
    return 0;
  }

  const heap = [];
  function push(f, i) {
    heap.push([f, i]);
    let k = heap.length - 1;
    while (k > 0) {
      const p = (k - 1) >> 1;
      if (heap[p][0] <= heap[k][0]) break;
      const tmp = heap[p]; heap[p] = heap[k]; heap[k] = tmp; k = p;
    }
  }
  function pop() {
    const out = heap[0];
    const last = heap.pop();
    if (!heap.length) return out;
    heap[0] = last;
    let k = 0;
    for (;;) {
      let l = k*2+1, r = l+1, s = k;
      if (l < heap.length && heap[l][0] < heap[s][0]) s = l;
      if (r < heap.length && heap[r][0] < heap[s][0]) s = r;
      if (s === k) break;
      const tmp = heap[k]; heap[k] = heap[s]; heap[s] = tmp; k = s;
    }
    return out;
  }

  push(heuristic(originIdx), originIdx);
  const seen = new Uint8Array(n);

  while (heap.length) {
    const item = pop();
    const u = item[1];
    if (seen[u]) continue;
    seen[u] = 1;
    if (destIdx != null && destIdx >= 0 && u === destIdx) break;
    const nbrs = adj[u];
    for (let nbi = 0; nbi < nbrs.length; nbi++) {
      const v = nbrs[nbi];
      if (seen[v]) continue;
      const meta = costs.get(u + ">" + v);
      if (!meta) continue;
      const nd = dist[u] + meta.cost;
      if (nd < dist[v]) {
        dist[v] = nd;
        prev[v] = u;
        prevEdgeW[v] = meta.weight;
        push(nd + heuristic(v), v);
      }
    }
  }

  function reconstruct(ti) {
    if (!isFinite(dist[ti])) return null;
    const pathNodes = [];
    const pathEdges = [];
    let cur = ti;
    while (cur !== -1) {
      pathNodes.push(cur);
      const p = prev[cur];
      if (p !== -1) pathEdges.push({from: p, to: cur, weight: prevEdgeW[cur]});
      cur = p;
    }
    pathNodes.reverse();
    pathEdges.reverse();
    let weightSum = 0;
    pathEdges.forEach(function(e) { weightSum += e.weight; });
    return {
      nodes: pathNodes,
      edges: pathEdges,
      cost: dist[ti],
      weightSum: weightSum,
    };
  }

  return {dist: dist, prev: prev, reconstruct: reconstruct};
}

function shortestPath(layer, origin, dest, method) {
  const idx = zoneIndex(layer);
  const si = idx[origin], ti = idx[dest];
  if (si == null || ti == null) return null;
  if (si === ti) return {nodes: [si], edges: [], cost: 0, weightSum: 0};
  const run = runDijkstra(
    layer,
    layer.edges || [],
    function(w) { return edgeCost(layer, w); },
    si,
    ti,
    method
  );
  return run ? run.reconstruct(ti) : null;
}

function singleSourceDeff(layer, origin) {
  const idx = zoneIndex(layer);
  const si = idx[origin];
  if (si == null) return null;
  const deffEdges = layer.deff_edges || [];
  if (!deffEdges.length) return null;
  const run = runDijkstra(
    layer,
    deffEdges,
    function(w) { return Number(w); },
    si,
    null,
    "dijkstra"
  );
  if (!run) return null;
  const ranking = [];
  for (let i = 0; i < layer.zones.length; i++) {
    if (i === si || !isFinite(run.dist[i])) continue;
    const path = run.reconstruct(i);
    if (!path) continue;
    ranking.push({
      nom: layer.zones[i],
      deff: run.dist[i],
      hops: path.edges.length,
      path: path,
    });
  }
  ranking.sort(function(a, b) { return a.deff - b.deff; });
  return {originIdx: si, ranking: ranking};
}

function weightToWidth(w, wMin, wMax) {
  if (!(wMax > wMin)) return 1.2;
  const t = Math.sqrt((w - wMin) / (wMax - wMin));
  return 0.6 + t * 4.5;
}

function drawNetwork(layer) {
  edgeLayer.clearLayers();
  if (!layer) return;
  const edges = layer.draw_edges || layer.edges || [];
  let wMin = Infinity, wMax = -Infinity;
  edges.forEach(function(e) {
    const w = e[2];
    if (w < wMin) wMin = w;
    if (w > wMax) wMax = w;
  });
  const nodes = layer.nodes;
  const opacity = viewMode === "deff" ? 0.08 : 0.28;
  edges.forEach(function(e) {
    const a = nodes[e[0]], b = nodes[e[1]];
    if (!a || !b) return;
    const w = e[2];
    L.polyline([[a.lat, a.lon], [b.lat, b.lon]], {
      color: layer.color || "#888",
      weight: weightToWidth(w, wMin, wMax),
      opacity: opacity,
      interactive: false,
    }).addTo(edgeLayer);
  });
}

function drawPath(layer, result) {
  pathLayer.clearLayers();
  if (!layer || !result) return;
  const nodes = layer.nodes;
  result.edges.forEach(function(e) {
    const a = nodes[e.from], b = nodes[e.to];
    if (!a || !b) return;
    L.polyline([[a.lat, a.lon], [b.lat, b.lon]], {
      color: "#ffae42",
      weight: 5,
      opacity: 0.95,
      interactive: false,
    }).addTo(pathLayer);
  });
  result.nodes.forEach(function(i, k) {
    const n = nodes[i];
    if (!n) return;
    L.circleMarker([n.lat, n.lon], {
      radius: k === 0 || k === result.nodes.length - 1 ? 7 : 4,
      color: "#fff",
      weight: 1.5,
      fillColor: k === 0 ? "#7cb87c" : (k === result.nodes.length - 1 ? "#b23b2e" : "#ffae42"),
      fillOpacity: 1,
    }).bindTooltip(layer.zones[i], {direction:"top"}).addTo(pathLayer);
  });
}

function drawDeffHighlights(layer) {
  pathLayer.clearLayers();
  if (!layer || !deffRanking.length) return;
  const nodes = layer.nodes;
  const selected = deffRanking.filter(function(r) {
    return highlightedDests.has(r.nom);
  });
  if (!selected.length) return;

  const edgeKey = {};
  selected.forEach(function(r) {
    (r.path.edges || []).forEach(function(e) {
      const key = e.from + ">" + e.to;
      if (!edgeKey[key]) edgeKey[key] = e;
    });
  });
  Object.keys(edgeKey).forEach(function(key) {
    const e = edgeKey[key];
    const a = nodes[e.from], b = nodes[e.to];
    if (!a || !b) return;
    L.polyline([[a.lat, a.lon], [b.lat, b.lon]], {
      color: "#5ec8e8",
      weight: 4.5,
      opacity: 0.9,
      interactive: false,
    }).addTo(pathLayer);
  });

  if (deffOriginNom) {
    const oi = zoneIndex(layer)[deffOriginNom];
    if (oi != null && nodes[oi]) {
      L.circleMarker([nodes[oi].lat, nodes[oi].lon], {
        radius: 8,
        color: "#fff",
        weight: 1.5,
        fillColor: "#7cb87c",
        fillOpacity: 1,
      }).bindTooltip(deffOriginNom, {direction:"top"}).addTo(pathLayer);
    }
  }
  selected.forEach(function(r) {
    const ti = zoneIndex(layer)[r.nom];
    if (ti == null || !nodes[ti]) return;
    L.circleMarker([nodes[ti].lat, nodes[ti].lon], {
      radius: 6,
      color: "#fff",
      weight: 1.2,
      fillColor: "#5ec8e8",
      fillOpacity: 1,
    }).bindTooltip(r.nom + " · D_eff=" + r.deff.toFixed(3), {direction:"top"}).addTo(pathLayer);
  });
}

function renderDeffRankList() {
  if (!deffRanking.length) {
    deffRankList.innerHTML = "<div class='deff-rank-empty'>No reachable zones from this origin on the D_eff network.</div>";
    return;
  }
  deffRankList.innerHTML = deffRanking.map(function(r, i) {
    const sel = highlightedDests.has(r.nom) ? " selected" : "";
    return "<button type='button' class='deff-rank-item" + sel + "' data-nom='" + esc(r.nom) + "'>" +
      "<span><span class='rank'>" + (i + 1) + ".</span> " + esc(r.nom) +
      " <span style='color:#777'>(" + r.hops + " hop" + (r.hops === 1 ? "" : "s") + ")</span></span>" +
      "<span class='deff-val'>" + r.deff.toFixed(3) + "</span></button>";
  }).join("");
}

function applyDefaultDeffHighlights() {
  highlightedDests = new Set();
  const n = Math.max(1, parseInt(deffTopNInput.value, 10) || DEFF_DEFAULT_TOP_N);
  deffRanking.slice(0, n).forEach(function(r) { highlightedDests.add(r.nom); });
}

function setViewMode(mode) {
  viewMode = mode === "deff" ? "deff" : "path";
  pathModeBlock.hidden = viewMode !== "path";
  deffModeBlock.hidden = viewMode !== "deff";
  legendPath.hidden = viewMode !== "path";
  legendDeff.hidden = viewMode !== "deff";
  pathLayer.clearLayers();
  drawNetwork(currentLayer);
  if (viewMode === "deff") {
    statusEl.textContent = "D_eff mode: pick an origin to rank zones by effective distance.";
    if (deffRanking.length) drawDeffHighlights(currentLayer);
  } else {
    statusEl.textContent = "Shortest-path mode: choose origin & destination, then compute.";
  }
}

function setLayer(id) {
  currentLayer = getLayer(id);
  deffRanking = [];
  highlightedDests = new Set();
  deffRankList.innerHTML = "<div class='deff-rank-empty'>Choose an origin and rank.</div>";
  drawNetwork(currentLayer);
  pathLayer.clearLayers();
  if (currentLayer) {
    layerNote.textContent = currentLayer.graph_note +
      " · friction: " + (currentLayer.friction === "inverse" ? "1 / weight" : "weight") +
      " · unit: " + currentLayer.unit;
    statusEl.textContent = currentLayer.label + ": " +
      currentLayer.zones.length + " nodes, " + currentLayer.edges.length + " edges" +
      (currentLayer.deff_edges ? (", " + currentLayer.deff_edges.length + " D_eff edges") : "") + ".";
  }
}

layerSelect.addEventListener("change", function() {
  setLayer(layerSelect.value);
});

function bindSearch(inputId, resultsId, wrapId, onPick) {
  const input = document.getElementById(inputId);
  const results = document.getElementById(resultsId);
  const wrap = document.getElementById(wrapId);
  let matches = [];
  let active = -1;

  function close() {
    results.hidden = true;
    results.innerHTML = "";
    matches = [];
    active = -1;
  }
  function render(q) {
    const query = String(q || "").trim().toLowerCase();
    if (!query || !currentLayer) { close(); return; }
    matches = currentLayer.zones.filter(function(z) {
      return z.toLowerCase().indexOf(query) !== -1;
    }).slice(0, 12);
    active = matches.length ? 0 : -1;
    if (!matches.length) {
      results.innerHTML = "<div class='search-empty'>No matches</div>";
      results.hidden = false;
      return;
    }
    results.innerHTML = matches.map(function(z, i) {
      return "<button type='button' class='search-option" + (i===0?" active":"") +
        "' data-nom='" + esc(z) + "'>" + esc(z) + "</button>";
    }).join("");
    results.hidden = false;
  }
  function setActive(i) {
    if (!matches.length) return;
    active = Math.max(0, Math.min(i, matches.length - 1));
    results.querySelectorAll(".search-option").forEach(function(el, j) {
      el.classList.toggle("active", j === active);
    });
  }

  L.DomEvent.disableClickPropagation(wrap);
  input.addEventListener("input", function() { render(input.value); });
  input.addEventListener("focus", function() { if (input.value.trim()) render(input.value); });
  input.addEventListener("keydown", function(e) {
    if (e.key === "ArrowDown") { e.preventDefault(); setActive(active + 1); }
    else if (e.key === "ArrowUp") { e.preventDefault(); setActive(active - 1); }
    else if (e.key === "Enter") {
      e.preventDefault();
      if (active >= 0 && matches[active]) onPick(matches[active]);
    } else if (e.key === "Escape") close();
  });
  results.addEventListener("mousedown", function(e) {
    const btn = e.target.closest(".search-option");
    if (!btn) return;
    e.preventDefault();
    onPick(btn.getAttribute("data-nom"));
  });
  document.addEventListener("click", function(e) {
    if (!wrap.contains(e.target)) close();
  });
  return {input: input, close: close, setValue: function(v) { input.value = v; close(); }};
}

function setOrigin(nom) {
  originNom = nom;
  originSearch.setValue(nom);
}
function setDest(nom) {
  destNom = nom;
  destSearch.setValue(nom);
}
function setDeffOrigin(nom) {
  deffOriginNom = nom;
  deffOriginSearch.setValue(nom);
}

const originSearch = bindSearch("origin-input", "origin-results", "origin-wrap", setOrigin);
const destSearch = bindSearch("dest-input", "dest-results", "dest-wrap", setDest);
const deffOriginSearch = bindSearch("deff-origin-input", "deff-origin-results", "deff-origin-wrap", setDeffOrigin);

originSearch.input.addEventListener("input", function() {
  if (!originSearch.input.value.trim()) originNom = null;
});
destSearch.input.addEventListener("input", function() {
  if (!destSearch.input.value.trim()) destNom = null;
});
deffOriginSearch.input.addEventListener("input", function() {
  if (!deffOriginSearch.input.value.trim()) deffOriginNom = null;
});

computeBtn.addEventListener("click", function() {
  if (!currentLayer) return;
  const o = originNom || originSearch.input.value.trim();
  const d = destNom || destSearch.input.value.trim();
  if (!o || !d) {
    statusEl.textContent = "Enter both Origin and Destination health zones.";
    return;
  }
  if (currentLayer.zones.indexOf(o) < 0 || currentLayer.zones.indexOf(d) < 0) {
    statusEl.textContent = "Both zones must exist in the selected layer.";
    return;
  }
  originNom = o; destNom = d;
  const result = shortestPath(currentLayer, o, d, selectedMethod);
  if (!result) {
    pathLayer.clearLayers();
    statusEl.textContent = "No path found between " + o + " and " + d +
      " on this network (" + selectedMethod + ").";
    return;
  }
  drawPath(currentLayer, result);
  const hops = result.edges.length;
  const pathNames = result.nodes.map(function(i) { return currentLayer.zones[i]; });
  const costLabel = currentLayer.friction === "inverse"
    ? ("friction cost Σ 1/flow = " + result.cost.toPrecision(4))
    : ("path cost = " + result.cost.toFixed(1) + " " + currentLayer.unit);
  statusEl.innerHTML =
    "<strong>" + esc(o) + " → " + esc(d) + "</strong><br/>" +
    "Method: " + esc(selectedMethod) + " · " + hops + " hop(s)<br/>" +
    costLabel + "<br/>" +
    "Edge weight sum: " + result.weightSum.toFixed(1) + " " + esc(currentLayer.unit) + "<br/>" +
    "<span style='color:#ccc'>" + pathNames.map(esc).join(" → ") + "</span>";
  if (result.nodes.length) {
    const latlngs = result.nodes.map(function(i) {
      const n = currentLayer.nodes[i];
      return [n.lat, n.lon];
    });
    map.fitBounds(L.latLngBounds(latlngs), {padding:[40,40], maxZoom:9});
  }
});

function runDeffRanking() {
  if (!currentLayer) return;
  const o = deffOriginNom || deffOriginSearch.input.value.trim();
  if (!o) {
    statusEl.textContent = "Enter an origin health zone for D_eff ranking.";
    return;
  }
  if (currentLayer.zones.indexOf(o) < 0) {
    statusEl.textContent = "Origin must exist in the selected layer.";
    return;
  }
  deffOriginNom = o;
  const result = singleSourceDeff(currentLayer, o);
  if (!result || !result.ranking.length) {
    deffRanking = [];
    highlightedDests = new Set();
    renderDeffRankList();
    pathLayer.clearLayers();
    statusEl.textContent = "No D_eff paths from " + o + " on this layer.";
    return;
  }
  deffRanking = result.ranking;
  applyDefaultDeffHighlights();
  renderDeffRankList();
  drawNetwork(currentLayer);
  drawDeffHighlights(currentLayer);
  const n = highlightedDests.size;
  statusEl.innerHTML =
    "<strong>D<sub>eff</sub> from " + esc(o) + "</strong><br/>" +
    deffRanking.length + " reachable zones · highlighting " + n + " path(s).<br/>" +
    "Closest: " + esc(deffRanking[0].nom) + " (D<sub>eff</sub>=" +
    deffRanking[0].deff.toFixed(3) + ").";
  const latlngs = [[currentLayer.nodes[result.originIdx].lat, currentLayer.nodes[result.originIdx].lon]];
  deffRanking.slice(0, n).forEach(function(r) {
    const ti = zoneIndex(currentLayer)[r.nom];
    if (ti != null) latlngs.push([currentLayer.nodes[ti].lat, currentLayer.nodes[ti].lon]);
  });
  if (latlngs.length > 1) map.fitBounds(L.latLngBounds(latlngs), {padding:[40,40], maxZoom:9});
}

deffComputeBtn.addEventListener("click", runDeffRanking);
deffResetBtn.addEventListener("click", function() {
  if (!deffRanking.length) return;
  applyDefaultDeffHighlights();
  renderDeffRankList();
  drawDeffHighlights(currentLayer);
});
deffRankList.addEventListener("click", function(e) {
  const btn = e.target.closest(".deff-rank-item");
  if (!btn) return;
  const nom = btn.getAttribute("data-nom");
  if (!nom) return;
  if (highlightedDests.has(nom)) highlightedDests.delete(nom);
  else highlightedDests.add(nom);
  renderDeffRankList();
  drawDeffHighlights(currentLayer);
});

setLayer(layerSelect.value);
setViewMode("path");
</script>
</body>
</html>
"""


def main() -> None:
    print("Building network shortest-path dashboard…")
    print(f"  DATA    = {DATA}")
    print(f"  GEOJSON = {GEOJSON}")
    payload = build_payload()
    html = HTML_TEMPLATE.replace(
        "__PAYLOAD__",
        json.dumps(payload, separators=(",", ":")),
    )
    OUT_HTML.write_text(html, encoding="utf-8")
    # GitHub Pages serves index.html from the site root.
    INDEX_HTML.write_text(html, encoding="utf-8")
    mb = OUT_HTML.stat().st_size / (1024 * 1024)
    print(f"wrote {OUT_HTML} and {INDEX_HTML.name} ({mb:.1f} MB)")


if __name__ == "__main__":
    main()
