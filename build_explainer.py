#!/usr/bin/env python3
"""Build the self-contained single-page interactive Best Explainer (index.html)
directly from verified results/explainer_data.json and results/raw_table_s1.json.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def build() -> None:
    explainer_data = json.loads((ROOT / "results/explainer_data.json").read_text())
    summary_data = json.loads((ROOT / "results/summary.json").read_text())
    data_json = json.dumps(explainer_data, separators=(",", ":"))
    hl = summary_data["headline"]

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Diversity Curves for Graph ML — Interactive Explainer (arXiv:2605.06466)</title>
<style>
  :root {{
    --bg: #f8fafc;
    --surface: #ffffff;
    --surface-2: #f1f5f9;
    --ink: #0f172a;
    --muted: #475569;
    --border: #e2e8f0;
    --accent: #1d4ed8;
    --accent-soft: #eff6ff;
    --er: #2563eb;
    --rpg: #059669;
    --sbm: #d97706;
    --rg: #dc2626;
    --radius: 10px;
    --font-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, Helvetica, Arial, sans-serif;
    --font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  }}
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0;
    padding: 0;
    background: var(--bg);
    color: var(--ink);
    font-family: var(--font-sans);
    font-size: 14px;
    line-height: 1.45;
  }}
  .page {{
    max-width: 1380px;
    margin: 0 auto;
    padding: 16px clamp(16px, 2.5vw, 28px) 22px;
  }}
  /* Top Header Bar */
  .topbar {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding-bottom: 12px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 12px;
  }}
  .title-block h1 {{
    margin: 0;
    font-size: 20px;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--ink);
  }}
  .title-block p {{
    margin: 2px 0 0;
    font-size: 13px;
    color: var(--muted);
  }}
  .kpi-strip {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
  }}
  .kpi {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 6px 10px;
    font-variant-numeric: tabular-nums;
  }}
  .kpi .k-lbl {{
    display: block;
    font-size: 11px;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }}
  .kpi .k-val {{
    font-family: var(--font-mono);
    font-weight: 700;
    font-size: 13.5px;
    color: var(--ink);
  }}
  .kpi.verified {{
    border-color: #bbf7d0;
    background: #f0fdf4;
  }}
  .kpi.verified .k-val {{ color: #166534; }}
  .links-row {{
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
  }}
  .pill-link {{
    font-size: 12px;
    font-weight: 600;
    text-decoration: none;
    color: var(--accent);
    background: var(--accent-soft);
    border: 1px solid #bfdbfe;
    padding: 5px 10px;
    border-radius: 999px;
  }}
  .pill-link:hover {{ background: #dbeafe; }}

  /* Lab Switcher */
  .tabs {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 12px;
  }}
  .tab-btn {{
    appearance: none;
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--muted);
    font-family: var(--font-sans);
    font-size: 13px;
    font-weight: 600;
    padding: 8px 14px;
    border-radius: 8px;
    cursor: pointer;
    transition: all 0.12s ease;
  }}
  .tab-btn:hover {{ border-color: #94a3b8; color: var(--ink); }}
  .tab-btn.active {{
    background: var(--ink);
    color: #ffffff;
    border-color: var(--ink);
  }}
  .tab-panel {{ display: none; }}
  .tab-panel.active {{ display: block; }}

  /* Cards & Grids */
  .panel {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 14px 16px;
  }}
  .panel-title {{
    margin: 0 0 4px;
    font-size: 15px;
    font-weight: 700;
    color: var(--ink);
  }}
  .panel-sub {{
    margin: 0 0 10px;
    font-size: 13px;
    color: var(--muted);
  }}
  .lab1-grid {{
    display: grid;
    grid-template-columns: 1.28fr 1fr;
    gap: 14px;
    align-items: stretch;
  }}
  .lab2-grid {{
    display: grid;
    grid-template-columns: 1.15fr 1fr;
    gap: 14px;
    align-items: stretch;
  }}
  .lab3-grid {{
    display: grid;
    grid-template-columns: 1fr 1.15fr;
    gap: 14px;
    align-items: stretch;
  }}
  @media (max-width: 960px) {{
    .lab1-grid, .lab2-grid, .lab3-grid {{ grid-template-columns: 1fr; }}
  }}

  /* Controls */
  .controls-bar {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px 12px;
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 12px;
    margin-bottom: 10px;
  }}
  .ctrl-group {{
    display: flex;
    align-items: center;
    gap: 6px;
    font-size: 12.5px;
    font-weight: 600;
    color: var(--ink);
  }}
  select, button.mini-btn {{
    font-family: var(--font-sans);
    font-size: 12.5px;
    padding: 4px 8px;
    border-radius: 6px;
    border: 1px solid #cbd5e1;
    background: #ffffff;
    color: var(--ink);
    cursor: pointer;
  }}
  button.mini-btn.primary {{
    background: var(--accent);
    color: #ffffff;
    border-color: var(--accent);
    font-weight: 600;
  }}
  button.mini-btn.active-toggle {{
    background: var(--ink);
    color: #ffffff;
    border-color: var(--ink);
    font-weight: 600;
  }}
  .slider-wrap {{
    display: flex;
    align-items: center;
    gap: 10px;
    flex: 1 1 240px;
  }}
  input[type="range"] {{
    flex: 1;
    accent-color: var(--accent);
    cursor: pointer;
  }}
  .scale-badge {{
    font-family: var(--font-mono);
    font-weight: 700;
    font-size: 13px;
    background: var(--ink);
    color: #ffffff;
    padding: 3px 8px;
    border-radius: 6px;
    min-width: 62px;
    text-align: center;
  }}

  /* Graph Pair Viewer */
  .graph-pair {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
  }}
  @media (max-width: 600px) {{
    .graph-pair {{ grid-template-columns: 1fr; }}
  }}
  .graph-box {{
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
    background: #fcfdff;
  }}
  .graph-hdr {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 6px;
    margin-bottom: 4px;
    font-size: 12.5px;
    font-weight: 700;
  }}
  .op-tag {{
    font-family: var(--font-mono);
    font-size: 11px;
    font-weight: 700;
    padding: 2px 6px;
    border-radius: 4px;
    border: 1px solid transparent;
  }}
  .op-contract {{ background: #fef3c7; color: #92400e; border-color: #fde68a; }}
  .op-upsample {{ background: #dbeafe; color: #1e40af; border-color: #bfdbfe; }}
  .op-original {{ background: #dcfce7; color: #166534; border-color: #bbf7d0; }}
  .op-anchor {{ background: #f1f5f9; color: #334155; border-color: #cbd5e1; }}
  .graph-svg {{
    width: 100%;
    height: 235px;
    display: block;
  }}
  .graph-stats {{
    display: flex;
    justify-content: space-between;
    font-family: var(--font-mono);
    font-size: 12px;
    color: var(--muted);
    border-top: 1px solid var(--border);
    padding-top: 6px;
    margin-top: 4px;
    font-variant-numeric: tabular-nums;
  }}
  .graph-stats strong {{ color: var(--ink); }}

  /* Formula Footnote */
  .formula-bar {{
    margin-top: 10px;
    padding: 8px 12px;
    background: var(--surface-2);
    border-left: 3px solid var(--accent);
    border-radius: 0 6px 6px 0;
    font-size: 12.5px;
    color: var(--ink);
  }}
  .formula-bar code {{
    font-family: var(--font-mono);
    background: #ffffff;
    padding: 1px 5px;
    border-radius: 4px;
    border: 1px solid var(--border);
    font-size: 12px;
  }}

  /* Charts */
  .chart-svg {{
    width: 100%;
    height: 330px;
    display: block;
  }}
  .scatter-svg {{
    width: 100%;
    height: 365px;
    display: block;
  }}
  .legend-inline {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    font-size: 12px;
    color: var(--muted);
    margin-top: 6px;
  }}
  .leg-item {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-weight: 600;
    color: var(--ink);
  }}
  .dot {{
    width: 10px;
    height: 10px;
    border-radius: 50%;
    display: inline-block;
  }}

  /* Tables */
  table.data-tbl {{
    width: 100%;
    border-collapse: collapse;
    font-size: 12.5px;
    font-variant-numeric: tabular-nums;
  }}
  table.data-tbl th {{
    text-align: left;
    font-size: 11.5px;
    color: var(--muted);
    border-bottom: 2px solid var(--border);
    padding: 6px 6px;
    white-space: nowrap;
  }}
  table.data-tbl td {{
    padding: 6px 6px;
    border-bottom: 1px solid var(--border);
    white-space: nowrap;
  }}
  table.data-tbl tr.best-row {{ background: #eff6ff; font-weight: 700; }}
  table.data-tbl tr.clickable {{ cursor: pointer; }}
  table.data-tbl tr.clickable:hover {{ background: #f8fafc; }}
  .num {{ text-align: right; font-family: var(--font-mono); }}
  .bar-cell {{
    width: 90px;
    padding-right: 8px;
  }}
  .mini-bar-bg {{
    width: 100%;
    height: 8px;
    background: #e2e8f0;
    border-radius: 4px;
    overflow: hidden;
  }}
  .mini-bar-fill {{
    height: 100%;
    border-radius: 4px;
  }}
  .callout-list {{
    margin: 10px 0 0;
    padding: 0;
    list-style: none;
    display: grid;
    gap: 6px;
  }}
  .callout-list li {{
    font-size: 12.5px;
    padding: 7px 10px;
    border-radius: 6px;
    background: var(--surface-2);
    border: 1px solid var(--border);
  }}
  .tooltip-line {{
    font-family: var(--font-mono);
    font-size: 12px;
    color: var(--muted);
    min-height: 18px;
    margin-top: 6px;
  }}
</style>
</head>
<body>
<div class="page">

  <!-- TOP HEADER & KPI STRIP -->
  <header class="topbar">
    <div class="title-block">
      <h1>Diversity Curves for Graph Representation Learning</h1>
      <p>Interactive Explainer &amp; Full Reproduction of <strong>arXiv:2605.06466</strong> (Limbeck et al., NeurIPS 2026): why coarsening + spread beats 6 baseline families across graph sizes.</p>
    </div>
    <div class="kpi-strip">
      <div class="kpi verified">
        <span class="k-lbl">Verdict (Table 1)</span>
        <span class="k-val">VERIFIED</span>
      </div>
      <div class="kpi">
        <span class="k-lbl">DivCurves Silh.</span>
        <span class="k-val">{hl['reproduced_divcurves_silh']:.3f} ± {hl['reproduced_divcurves_silh_std']:.3f}</span>
      </div>
      <div class="kpi">
        <span class="k-lbl">Best Baseline</span>
        <span class="k-val">{hl['reproduced_best_baseline_silh']:.3f} (SP Kernel)</span>
      </div>
      <div class="kpi">
        <span class="k-lbl">10 Regenerated Seeds</span>
        <span class="k-val">{hl['multiseed_10_seeds_passing_criterion']}/{hl['multiseed_10_total_seeds']} Pass ({hl['multiseed_10_divcurves_silh_mean']:.3f})</span>
      </div>
      <div class="links-row">
        <a class="pill-link" href="https://arxiv.org/abs/2605.06466" target="_blank" rel="noopener">Paper</a>
        <a class="pill-link" href="https://huggingface.co/datasets/Arunvarma2565/diversity-curves-graph-benchmark" target="_blank" rel="noopener">HF Dataset + Toolkit</a>
        <a class="pill-link" href="README.md" target="_blank" rel="noopener">Full Report</a>
      </div>
    </div>
  </header>

  <!-- LAB TABS -->
  <nav class="tabs" role="tablist" aria-label="Interactive Explainer Labs">
    <button class="tab-btn active" data-tab="lab1" role="tab" aria-selected="true">1. How Coarsening Aligns Graph Sizes (Live Slider)</button>
    <button class="tab-btn" data-tab="lab2" role="tab" aria-selected="false">2. Why Baselines Fail: 240-Graph Embedding Explorer</button>
    <button class="tab-btn" data-tab="lab3" role="tab" aria-selected="false">3. Theorem 3 Expressivity &amp; Full Table 1 Verification</button>
  </nav>

  <!-- =================================================================== -->
  <!-- LAB 1: INTERACTIVE COARSENING + UPSAMPLING + SPREAD ALIGNMENT       -->
  <!-- =================================================================== -->
  <section id="lab1" class="tab-panel active">
    <div class="controls-bar">
      <div class="ctrl-group">
        <span>Preset:</span>
        <button class="mini-btn active-toggle" id="preset-same">Small vs. Large SBM (12 vs 26)</button>
        <button class="mini-btn" id="preset-diff">SBM vs. RG (Both n=26)</button>
        <button class="mini-btn" id="preset-er">ER vs. RPG (12 vs 26)</button>
      </div>
      <div class="ctrl-group">
        <label for="sel-a">Graph A:</label>
        <select id="sel-a"></select>
        <label for="sel-b">Graph B:</label>
        <select id="sel-b"></select>
      </div>
      <div class="slider-wrap">
        <button class="mini-btn primary" id="btn-play">Play</button>
        <label for="k-slider" style="font-size:12.5px;font-weight:600;white-space:nowrap;">Matched size k:</label>
        <input id="k-slider" type="range" min="1" max="29" value="18" step="1" />
        <span class="scale-badge" id="k-badge">k = 18</span>
      </div>
    </div>

    <div class="lab1-grid">
      <!-- Left: Side-by-side live graphs -->
      <div class="panel">
        <h2 class="panel-title">Step 1: Force Both Graphs to the Exact Same Size k</h2>
        <p class="panel-sub">Large graphs shrink via <strong>random edge contraction</strong>; small graphs grow via <strong>node duplication</strong>. Node color &amp; size show each node's spread weight w<sub>x</sub> = 1 / &Sigma;<sub>y</sub> exp(&minus;d(x,y)).</p>
        <div class="graph-pair">
          <div class="graph-box">
            <div class="graph-hdr">
              <span id="hdr-a">Graph A</span>
              <span class="op-tag op-upsample" id="op-a">upsample</span>
            </div>
            <svg id="svg-a" class="graph-svg" viewBox="0 0 280 235"></svg>
            <div class="graph-stats">
              <span>Orig: <strong id="orig-a">n=12</strong></span>
              <span>Edges: <strong id="edges-a">0</strong></span>
              <span>Div(G<sub>k</sub>): <strong id="div-a">0.00</strong></span>
            </div>
          </div>
          <div class="graph-box">
            <div class="graph-hdr">
              <span id="hdr-b">Graph B</span>
              <span class="op-tag op-contract" id="op-b">contract</span>
            </div>
            <svg id="svg-b" class="graph-svg" viewBox="0 0 280 235"></svg>
            <div class="graph-stats">
              <span>Orig: <strong id="orig-b">n=26</strong></span>
              <span>Edges: <strong id="edges-b">0</strong></span>
              <span>Div(G<sub>k</sub>): <strong id="div-b">0.00</strong></span>
            </div>
          </div>
        </div>
        <div class="formula-bar">
          <strong>Intuition:</strong> Spread <code>Div(G) = &Sigma;<sub>x</sub> 1 / &Sigma;<sub>y</sub> e<sup>&minus;d(x,y)</sup></code> counts the <em>effective number of distinct nodes</em>. Dense cliques (ER) have short distances so spread stays low (~3.0 at k=29); spatially stretched graphs (RG) have long paths so spread grows near ~10.0. Comparing two graphs at <em>every</em> matched size k &isin; {{1..29}} removes raw size bias!
        </div>
      </div>

      <!-- Right: Live Diversity Curves Plot -->
      <div class="panel">
        <h2 class="panel-title">Step 2: Read Off the 29-D Diversity Curve Vector</h2>
        <p class="panel-sub">Shaded bands show all 240 benchmark graphs (mean ± SD per family). Watch how a 12-node and 26-node graph from the same family trace the same band.</p>
        <svg id="svg-curves" class="chart-svg" viewBox="0 0 520 330"></svg>
        <div class="legend-inline">
          <span class="leg-item"><span class="dot" style="background:var(--er)"></span>ER (p=0.75)</span>
          <span class="leg-item"><span class="dot" style="background:var(--rpg)"></span>RPG (3 blocks)</span>
          <span class="leg-item"><span class="dot" style="background:var(--sbm)"></span>SBM (4 blocks)</span>
          <span class="leg-item"><span class="dot" style="background:var(--rg)"></span>RG (r=0.25)</span>
          <span class="leg-item" style="margin-left:auto;font-family:var(--font-mono);font-size:11.5px;">L2 dist(A,B): <strong id="l2-ab">0.00</strong></span>
        </div>
      </div>
    </div>
  </section>

  <!-- =================================================================== -->
  <!-- LAB 2: 240-GRAPH EMBEDDING EXPLORER (MODEL VS SIZE COLORING)        -->
  <!-- =================================================================== -->
  <section id="lab2" class="tab-panel">
    <div class="controls-bar">
      <div class="ctrl-group">
        <label for="sel-method">Method:</label>
        <select id="sel-method"></select>
      </div>
      <div class="ctrl-group">
        <span>Color 240 graphs by:</span>
        <button class="mini-btn active-toggle" id="color-model">True Model (ER / RPG / SBM / RG)</button>
        <button class="mini-btn" id="color-size">Graph Size n (10 &rarr; 29)</button>
      </div>
      <div class="ctrl-group" style="margin-left:auto;font-family:var(--font-mono);font-size:12px;">
        <span id="method-quick-stats">Silh: 0.423 | Size &rho;: +0.036</span>
      </div>
    </div>

    <div class="lab2-grid">
      <div class="panel">
        <h2 class="panel-title" id="scatter-title">2D PCA of Diversity Curves on All 240 Benchmark Graphs</h2>
        <p class="panel-sub" id="scatter-sub">Flip between Model and Graph Size coloring: baselines stretch graphs along a size gradient, while Diversity Curves keep families separate.</p>
        <svg id="svg-scatter" class="scatter-svg" viewBox="0 0 560 365"></svg>
        <div class="tooltip-line" id="scatter-tip">Hover any point to inspect graph_id, family, node count n, and edge count.</div>
      </div>

      <div class="panel">
        <h2 class="panel-title">Table 1 Comparison: Click Any Row to Inspect Its Geometry</h2>
        <p class="panel-sub"><strong>Size &rho;</strong> = Spearman correlation between pairwise embedding distance and |n<sub>i</sub> &minus; n<sub>j</sub>| (closer to 0 = size-invariant).</p>
        <div style="overflow-x:auto;">
          <table class="data-tbl" id="tbl-methods">
            <thead>
              <tr>
                <th>Method</th>
                <th class="num">Silh. (Exact)</th>
                <th class="num">10-Seed</th>
                <th class="num">Size &rho;</th>
                <th class="bar-cell">Silhouette</th>
              </tr>
            </thead>
            <tbody></tbody>
          </table>
        </div>
        <div class="formula-bar" style="margin-top:10px;">
          <strong>Key Ablation Proof:</strong> Keeping the exact same shortest-path spread but removing coarsening (<em>Spread Function</em>) makes Size &rho; jump from <code>+0.036</code> to <code>+0.777</code> and collapses Silhouette from <code>0.423</code> to <code>0.033</code>.
        </div>
      </div>
    </div>
  </section>

  <!-- =================================================================== -->
  <!-- LAB 3: THEOREM 3 EXPRESSIVITY & FULL VERIFICATION                   -->
  <!-- =================================================================== -->
  <section id="lab3" class="tab-panel">
    <div class="lab3-grid">
      <div class="panel">
        <h2 class="panel-title">Theorem 3: Why Edge Contraction Strictly Increases Expressivity</h2>
        <p class="panel-sub">Both 6-node, 3-regular graphs below have the <em>exact same</em> shortest-path distance profile, so raw spread <code>Div(G)</code> cannot tell them apart. Contracting <strong>one edge</strong> immediately separates them.</p>
        <div class="controls-bar" style="margin-bottom:8px;">
          <button class="mini-btn active-toggle" id="thm-raw">Before Contraction (n=6)</button>
          <button class="mini-btn" id="thm-c1">After 1 Edge Contraction (n=5)</button>
          <span style="margin-left:auto;font-family:var(--font-mono);font-size:12px;" id="thm-delta">&Delta; = 0.0000 (blind!)</span>
        </div>
        <div class="graph-pair">
          <div class="graph-box">
            <div class="graph-hdr">
              <span>K<sub>3,3</sub> (Bipartite, 0 triangles)</span>
              <span class="op-tag op-original" id="thm-tag-a">n=6</span>
            </div>
            <svg id="svg-thm-a" class="graph-svg" style="height:200px;" viewBox="0 0 260 200"></svg>
            <div class="graph-stats">
              <span>Mean Spread: <strong id="thm-sp-a">2.5271</strong></span>
              <span id="thm-note-a">All 9 edges &rarr; 2.1911</span>
            </div>
          </div>
          <div class="graph-box">
            <div class="graph-hdr">
              <span>Triangular Prism (2 triangles)</span>
              <span class="op-tag op-original" id="thm-tag-b">n=6</span>
            </div>
            <svg id="svg-thm-b" class="graph-svg" style="height:200px;" viewBox="0 0 260 200"></svg>
            <div class="graph-stats">
              <span>Mean Spread: <strong id="thm-sp-b">2.5271</strong></span>
              <span id="thm-note-b">6 tri. edges &rarr; 2.2849</span>
            </div>
          </div>
        </div>
        <div class="formula-bar">
          <strong>Why?</strong> Contracting a triangle edge in the Prism merges two vertices that share a common neighbor, keeping the 5-node graph sparser (spread <code>2.2849</code>). Contracting any edge in triangle-free K<sub>3,3</sub> creates a universal degree-4 hub (spread <code>2.1911</code>).
        </div>
      </div>

      <div class="panel">
        <h2 class="panel-title">Complete Reproduction Audit &amp; 10-Seed Stress Test</h2>
        <p class="panel-sub">Exact author seed reproduces Table 1 / Table S.1 to 0.000 difference on all headline methods; 10/10 fresh regenerated 240-graph datasets (2,400 graphs) pass the falsification criterion.</p>
        <svg id="svg-seeds" style="width:100%;height:175px;display:block;" viewBox="0 0 560 175"></svg>
        <ul class="callout-list">
          <li><strong>Primary Claim (Verified):</strong> Shortest-path Diversity Curves reach <code>0.423 ± 0.034</code> exact (paper <code>0.423 ± 0.034</code>) and <code>0.447 ± 0.014</code> across 10 regenerated seeds (min <code>0.422</code>, all &ge; 0.35 floor and &gt; +0.118 above best baseline).</li>
          <li><strong>Upstream Packaging Fix (<code>toper==1.0.3</code>):</strong> Unmodified PyPI <code>toper</code> crashes in <code>reduce_thresholds()</code> missing <code>max_len</code> on <code>popularity</code> filtration; our toolkit applies an automatic runtime fix that restores exact Table S.1 numbers.</li>
          <li><strong>Secondary Metric Audit (<code>make_splits</code>):</strong> Upstream <code>utils.py:69</code> stores positional <code>GroupShuffleSplit</code> indices into <code>train_ok_split</code>, causing 15&ndash;21/24 test graphs/fold to overlap with train on secondary kNN accuracy. Primary Silhouette Score is unaffected; our toolkit reports both leak-free CV (<code>0.896</code>) and upstream-exact CV (<code>0.904</code>).</li>
          <li><strong>Open Artifact Dataset &amp; Toolkit:</strong> All 240 graphs, precomputed Diversity Curves, 6 baseline embeddings, kernel distance matrices, and <code>divcurves_bench</code> unified API are packaged for <code>datasets.load_dataset("Arunvarma2565/diversity-curves-graph-benchmark")</code>.</li>
        </ul>
      </div>
    </div>
  </section>

</div>

<script>
const DATA = {data_json};
const MODEL_COLORS = {{ ER: "#2563eb", RPG: "#059669", SBM: "#d97706", RG: "#dc2626" }};
const MODELS = ["ER", "RPG", "SBM", "RG"];

// ---- Tab Switching ----
document.querySelectorAll(".tab-btn").forEach(btn => {{
  btn.addEventListener("click", () => {{
    document.querySelectorAll(".tab-btn").forEach(b => {{ b.classList.remove("active"); b.setAttribute("aria-selected", "false"); }});
    document.querySelectorAll(".tab-panel").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    btn.setAttribute("aria-selected", "true");
    document.getElementById(btn.dataset.tab).classList.add("active");
  }});
}});

// ---- Helper: SVG element ----
function el(tag, attrs = {{}}, text = null) {{
  const n = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (text !== null) n.textContent = text;
  return n;
}}

// ---- Heat color for node spread weight w_x in [0.15, 1.0] ----
function weightColor(w) {{
  const t = Math.max(0, Math.min(1, (w - 0.14) / 0.56));
  // Cool slate-blue (#3b82f6) -> teal -> warm amber -> deep crimson (#dc2626)
  const stops = [
    [37, 99, 235],
    [14, 165, 233],
    [245, 158, 11],
    [220, 38, 38]
  ];
  const s = t * (stops.length - 1);
  const idx = Math.min(stops.length - 2, Math.floor(s));
  const f = s - idx;
  const r = Math.round(stops[idx][0] + f * (stops[idx + 1][0] - stops[idx][0]));
  const g = Math.round(stops[idx][1] + f * (stops[idx + 1][1] - stops[idx][1]));
  const b = Math.round(stops[idx][2] + f * (stops[idx + 1][2] - stops[idx][2]));
  return `rgb(${{r}},${{g}},${{b}})`;
}}

function viridisColor(n) {{
  const t = Math.max(0, Math.min(1, (n - 10) / 19));
  const stops = [[68,1,84],[59,82,139],[33,145,140],[94,201,98],[253,231,37]];
  const s = t * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(s));
  const f = s - i;
  const r = Math.round(stops[i][0] + f * (stops[i + 1][0] - stops[i][0]));
  const g = Math.round(stops[i][1] + f * (stops[i + 1][1] - stops[i][1]));
  const b = Math.round(stops[i][2] + f * (stops[i + 1][2] - stops[i][2]));
  return `rgb(${{r}},${{g}},${{b}})`;
}}

// ---- Lab 1: Coarsening & Alignment ----
const exKeys = Object.keys(DATA.exemplars);
const selA = document.getElementById("sel-a");
const selB = document.getElementById("sel-b");
exKeys.forEach(k => {{
  const ex = DATA.exemplars[k];
  const lbl = `${{ex.model}} (n=${{ex.orig_n}}, id=${{ex.graph_id}})`;
  selA.appendChild(new Option(lbl, k));
  selB.appendChild(new Option(lbl, k));
}});
selA.value = "SBM_12";
selB.value = "SBM_26";

function getSnapAtK(ex, k) {{
  if (ex.trajectory[String(k)]) return ex.trajectory[String(k)];
  // Fallback for disconnected graphs below #components: show smallest available snapshot
  const avail = Object.keys(ex.trajectory).map(Number).sort((a, b) => a - b);
  let best = avail[0];
  for (const a of avail) {{ if (a <= k) best = a; }}
  return ex.trajectory[String(best)];
}}

function drawGraph(svgId, ex, k, hdrId, opId, origId, edgesId, divId) {{
  const svg = document.getElementById(svgId);
  svg.innerHTML = "";
  const snap = getSnapAtK(ex, k);
  const nodes = snap.nodes;
  const edges = snap.edges;
  const weights = snap.weights;
  const cx = 140, cy = 117, R = nodes.length === 1 ? 0 : 88;
  const pos = {{}};
  nodes.forEach((u, i) => {{
    const ang = (2 * Math.PI * i) / nodes.length - Math.PI / 2;
    pos[u] = [cx + R * Math.cos(ang), cy + R * Math.sin(ang)];
  }});

  // Edges
  edges.forEach(([u, v]) => {{
    if (!pos[u] || !pos[v]) return;
    const isUp = u.includes("upsample") || v.includes("upsample");
    svg.appendChild(el("line", {{
      x1: pos[u][0], y1: pos[u][1], x2: pos[v][0], y2: pos[v][1],
      stroke: isUp ? "#93c5fd" : "#cbd5e1",
      "stroke-width": edges.length > 90 ? "0.9" : "1.4",
      "stroke-dasharray": isUp ? "3,2" : "none",
      "stroke-opacity": edges.length > 120 ? "0.55" : "0.85"
    }}));
  }});

  // Nodes
  nodes.forEach(u => {{
    const w = weights[u] ?? 0.5;
    const isUp = u.includes("upsample");
    const r = Math.max(4.5, Math.min(11, 4.2 + w * 6.5));
    const g = el("g");
    g.appendChild(el("circle", {{
      cx: pos[u][0], cy: pos[u][1], r: r.toFixed(1),
      fill: weightColor(w),
      stroke: isUp ? "#1d4ed8" : "#ffffff",
      "stroke-width": isUp ? "2" : "1.4"
    }}));
    const title = el("title", {{}}, `Node ${{u}} | weight w_x = ${{w.toFixed(3)}}`);
    g.appendChild(title);
    svg.appendChild(g);
  }});

  // Colorbar mini legend inside bottom-left
  svg.appendChild(el("text", {{ x: 6, y: 228, fill: "#64748b", "font-size": "10.5", "font-family": "var(--font-mono)" }}, `w_x: low (dense) \u2192 high (isolated)`));

  document.getElementById(hdrId).innerHTML = `<span style="color:${{MODEL_COLORS[ex.model]}}">\u25cf</span> ${{ex.model}} (orig n=${{ex.orig_n}})`;
  const opEl = document.getElementById(opId);
  const op = k === ex.orig_n ? "original" : (k > ex.orig_n ? "upsample" : (k === 1 ? "anchor" : "contract"));
  opEl.textContent = op === "upsample" ? `+${{k - ex.orig_n}} upsampled` : (op === "contract" ? `${{ex.orig_n - k}} contracted` : op);
  opEl.className = "op-tag op-" + op;
  document.getElementById(origId).textContent = `n=${{ex.orig_n}}`;
  document.getElementById(edgesId).textContent = String(edges.length);
  const curveVal = ex.curve[k - 1];
  document.getElementById(divId).textContent = curveVal.toFixed(2);
}}

function drawCurvesChart(exA, exB, k) {{
  const svg = document.getElementById("svg-curves");
  svg.innerHTML = "";
  const W = 520, H = 330, pad = {{ l: 46, r: 18, t: 18, b: 38 }};
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
  const maxY = 12.2;
  const sx = s => pad.l + ((s - 1) / 28) * pw;
  const sy = v => pad.t + ph - (v / maxY) * ph;

  // Gridlines
  for (let yv = 0; yv <= 12; yv += 2) {{
    svg.appendChild(el("line", {{ x1: pad.l, y1: sy(yv), x2: W - pad.r, y2: sy(yv), stroke: "#e2e8f0", "stroke-width": 1 }}));
    svg.appendChild(el("text", {{ x: pad.l - 8, y: sy(yv) + 4, "text-anchor": "end", fill: "#64748b", "font-size": 11, "font-family": "var(--font-mono)" }}, String(yv)));
  }}
  for (const xv of [1, 5, 10, 15, 20, 25, 29]) {{
    svg.appendChild(el("line", {{ x1: sx(xv), y1: pad.t, x2: sx(xv), y2: H - pad.b, stroke: "#f1f5f9", "stroke-width": 1 }}));
    svg.appendChild(el("text", {{ x: sx(xv), y: H - pad.b + 16, "text-anchor": "middle", fill: "#64748b", "font-size": 11, "font-family": "var(--font-mono)" }}, String(xv)));
  }}
  svg.appendChild(el("text", {{ x: pad.l + pw / 2, y: H - 5, "text-anchor": "middle", fill: "#334155", "font-size": 12, "font-weight": 600 }}, "Matched Cardinality k (1..29)"));
  svg.appendChild(el("text", {{ x: 14, y: pad.t + ph / 2, "text-anchor": "middle", fill: "#334155", "font-size": 12, "font-weight": 600, transform: `rotate(-90 14 ${{pad.t + ph / 2}})` }}, "Spread Div(G_k)"));

  // Family mean ± SD bands
  MODELS.forEach(m => {{
    const mc = DATA.model_curves[m];
    const upper = mc.mean.map((v, i) => `${{sx(i + 1).toFixed(1)}},${{sy(v + mc.std[i]).toFixed(1)}}`);
    const lower = mc.mean.map((v, i) => `${{sx(i + 1).toFixed(1)}},${{sy(Math.max(0, v - mc.std[i])).toFixed(1)}}`).reverse();
    svg.appendChild(el("polygon", {{ points: upper.concat(lower).join(" "), fill: MODEL_COLORS[m], "fill-opacity": "0.13" }}));
    const linePts = mc.mean.map((v, i) => `${{sx(i + 1).toFixed(1)}},${{sy(v).toFixed(1)}}`).join(" ");
    svg.appendChild(el("polyline", {{ points: linePts, fill: "none", stroke: MODEL_COLORS[m], "stroke-width": "1.6", "stroke-opacity": "0.55" }}));
  }});

  // Active vertical cursor k
  svg.appendChild(el("line", {{ x1: sx(k), y1: pad.t, x2: sx(k), y2: H - pad.b, stroke: "#0f172a", "stroke-width": "1.5", "stroke-dasharray": "4,3" }}));

  // Graph A & B curves
  [[exA, "A", "none"], [exB, "B", "6,3"]].forEach(([ex, tag, dash]) => {{
    const pts = ex.curve.map((v, i) => `${{sx(i + 1).toFixed(1)}},${{sy(v).toFixed(1)}}`).join(" ");
    svg.appendChild(el("polyline", {{
      points: pts, fill: "none", stroke: "#0f172a", "stroke-width": "3.6", "stroke-opacity": "0.18", "stroke-dasharray": dash
    }}));
    svg.appendChild(el("polyline", {{
      points: pts, fill: "none", stroke: MODEL_COLORS[ex.model], "stroke-width": "2.6", "stroke-dasharray": dash
    }}));
    const valK = ex.curve[k - 1];
    svg.appendChild(el("circle", {{ cx: sx(k), cy: sy(valK), r: 5.5, fill: MODEL_COLORS[ex.model], stroke: "#0f172a", "stroke-width": "1.8" }}));
    svg.appendChild(el("text", {{
      x: Math.min(W - 60, sx(k) + 8), y: sy(valK) + (tag === "A" ? -7 : 14),
      fill: "#0f172a", "font-size": 11.5, "font-weight": 700, "font-family": "var(--font-mono)"
    }}, `${{tag}}: ${{valK.toFixed(2)}}`));
  }});

  // L2 distance between A and B curves
  let sq = 0;
  for (let i = 0; i < 29; i++) sq += Math.pow(exA.curve[i] - exB.curve[i], 2);
  document.getElementById("l2-ab").textContent = Math.sqrt(sq).toFixed(2);
}}

function renderLab1() {{
  const k = Number(document.getElementById("k-slider").value);
  document.getElementById("k-badge").textContent = `k = ${{k}}`;
  const exA = DATA.exemplars[selA.value];
  const exB = DATA.exemplars[selB.value];
  drawGraph("svg-a", exA, k, "hdr-a", "op-a", "orig-a", "edges-a", "div-a");
  drawGraph("svg-b", exB, k, "hdr-b", "op-b", "orig-b", "edges-b", "div-b");
  drawCurvesChart(exA, exB, k);
}}

document.getElementById("k-slider").addEventListener("input", renderLab1);
selA.addEventListener("change", renderLab1);
selB.addEventListener("change", renderLab1);

function setPreset(a, b, btnId) {{
  selA.value = a; selB.value = b;
  ["preset-same", "preset-diff", "preset-er"].forEach(id => document.getElementById(id).classList.remove("active-toggle"));
  document.getElementById(btnId).classList.add("active-toggle");
  renderLab1();
}}
document.getElementById("preset-same").addEventListener("click", () => setPreset("SBM_12", "SBM_26", "preset-same"));
document.getElementById("preset-diff").addEventListener("click", () => setPreset("SBM_26", "RG_26", "preset-diff"));
document.getElementById("preset-er").addEventListener("click", () => setPreset("ER_12", "RPG_26", "preset-er"));

let playTimer = null;
document.getElementById("btn-play").addEventListener("click", () => {{
  const btn = document.getElementById("btn-play");
  if (playTimer) {{
    clearInterval(playTimer); playTimer = null; btn.textContent = "Play";
  }} else {{
    btn.textContent = "Pause";
    playTimer = setInterval(() => {{
      const sl = document.getElementById("k-slider");
      sl.value = String((Number(sl.value) % 29) + 1);
      renderLab1();
    }}, 340);
  }}
}});

// ---- Lab 2: 240-Graph Embedding Explorer ----
const methodNames = Object.keys(DATA.projections);
const selMethod = document.getElementById("sel-method");
methodNames.forEach(m => selMethod.appendChild(new Option(m, m)));
let colorMode = "model";

function renderMethodsTable() {{
  const tbody = document.querySelector("#tbl-methods tbody");
  tbody.innerHTML = "";
  const cur = selMethod.value;
  methodNames.forEach((m, idx) => {{
    const p = DATA.projections[m];
    const tr = document.createElement("tr");
    tr.className = "clickable" + (m === cur ? " best-row" : "");
    const barPct = Math.max(2, Math.min(100, ((p.silh + 0.12) / 0.60) * 100));
    const barCol = p.silh >= 0.35 ? "#2563eb" : (p.silh >= 0.2 ? "#d97706" : "#94a3b8");
    const rhoStyle = Math.abs(p.size_rho) > 0.35 ? "color:#b91c1c;font-weight:700;" : "";
    tr.innerHTML = `
      <td>${{m.replace(" (Shortest Path)", "")}}</td>
      <td class="num">${{p.silh.toFixed(3)}}</td>
      <td class="num">${{p.ms_silh.toFixed(3)}}</td>
      <td class="num" style="${{rhoStyle}}">${{p.size_rho >= 0 ? "+" : ""}}${{p.size_rho.toFixed(3)}}</td>
      <td class="bar-cell"><div class="mini-bar-bg"><div class="mini-bar-fill" style="width:${{barPct.toFixed(1)}}%;background:${{barCol}}"></div></div></td>
    `;
    tr.addEventListener("click", () => {{ selMethod.value = m; renderLab2(); }});
    tbody.appendChild(tr);
  }});
}}

function renderLab2() {{
  const m = selMethod.value;
  const p = DATA.projections[m];
  document.getElementById("method-quick-stats").textContent =
    `Silh: ${{p.silh.toFixed(3)}} \u00b1 ${{p.silh_std.toFixed(3)}} | 10-Seed: ${{p.ms_silh.toFixed(3)}} | Size \u03c1: ${{p.size_rho >= 0 ? "+" : ""}}${{p.size_rho.toFixed(3)}}`;
  document.getElementById("scatter-title").textContent = `2D Geometry of ${{m}} (240 Benchmark Graphs)`;

  const svg = document.getElementById("svg-scatter");
  svg.innerHTML = "";
  const W = 560, H = 365, pad = 28;
  svg.appendChild(el("rect", {{ x: pad, y: pad, width: W - 2 * pad, height: H - 2 * pad, fill: "#fcfdff", stroke: "#e2e8f0", rx: 6 }}));

  p.coords.forEach(([nx, ny], i) => {{
    const meta = DATA.graphs_meta[i];
    const cx = pad + 18 + ((nx + 1) / 2) * (W - 2 * pad - 36);
    const cy = pad + 18 + ((1 - ny) / 2) * (H - 2 * pad - 36);
    const fill = colorMode === "model" ? MODEL_COLORS[meta.model] : viridisColor(meta.n);
    const c = el("circle", {{ cx: cx.toFixed(1), cy: cy.toFixed(1), r: "4.6", fill, "fill-opacity": "0.86", stroke: "#ffffff", "stroke-width": "0.9" }});
    c.style.cursor = "pointer";
    c.addEventListener("mouseenter", () => {{
      c.setAttribute("r", "7");
      document.getElementById("scatter-tip").textContent =
        `graph_id=${{meta.id}} | model=${{meta.model}} | nodes n=${{meta.n}} | edges=${{meta.edges}} | components=${{meta.comp}}`;
    }});
    c.addEventListener("mouseleave", () => c.setAttribute("r", "4.6"));
    svg.appendChild(c);
  }});

  // Legend inside top-right
  if (colorMode === "model") {{
    MODELS.forEach((mdl, idx) => {{
      const lx = W - pad - 56, ly = pad + 16 + idx * 18;
      svg.appendChild(el("circle", {{ cx: lx, cy: ly - 4, r: 4.5, fill: MODEL_COLORS[mdl] }}));
      svg.appendChild(el("text", {{ x: lx + 9, y: ly, fill: "#334155", "font-size": 11.5, "font-weight": 600 }}, mdl));
    }});
  }} else {{
    const lx = W - pad - 110, ly = pad + 14;
    svg.appendChild(el("text", {{ x: lx, y: ly, fill: "#334155", "font-size": 11, "font-weight": 600 }}, "n = 10 \u2192 29"));
    for (let s = 0; s < 20; s++) {{
      svg.appendChild(el("rect", {{ x: lx + s * 4.5, y: ly + 6, width: 5, height: 9, fill: viridisColor(10 + s) }}));
    }}
  }}
  renderMethodsTable();
}}

selMethod.addEventListener("change", renderLab2);
document.getElementById("color-model").addEventListener("click", () => {{
  colorMode = "model";
  document.getElementById("color-model").classList.add("active-toggle");
  document.getElementById("color-size").classList.remove("active-toggle");
  renderLab2();
}});
document.getElementById("color-size").addEventListener("click", () => {{
  colorMode = "size";
  document.getElementById("color-size").classList.add("active-toggle");
  document.getElementById("color-model").classList.remove("active-toggle");
  renderLab2();
}});

// ---- Lab 3: Theorem 3 Expressivity + 10-Seed Strip ----
let thmStep = 0;
function renderThm3() {{
  const t3 = DATA.theorem3;
  const gA = t3.graph_A, gB = t3.graph_B;
  const drawMini = (svgId, edges, pos, contractedEdge) => {{
    const svg = document.getElementById(svgId);
    svg.innerHTML = "";
    const keepNodes = new Set([0,1,2,3,4,5]);
    let effEdges = edges.map(e => [...e]);
    if (contractedEdge) {{
      const [u, v] = contractedEdge;
      keepNodes.delete(v);
      const seen = new Set();
      effEdges = [];
      edges.forEach(([a, b]) => {{
        let na = a === v ? u : a, nb = b === v ? u : b;
        if (na === nb) return;
        const key = na < nb ? `${{na}}-${{nb}}` : `${{nb}}-${{na}}`;
        if (!seen.has(key)) {{ seen.add(key); effEdges.push([na, nb]); }}
      }});
    }}
    effEdges.forEach(([a, b]) => {{
      svg.appendChild(el("line", {{ x1: pos[a][0], y1: pos[a][1], x2: pos[b][0], y2: pos[b][1], stroke: "#94a3b8", "stroke-width": 2 }}));
    }});
    if (!contractedEdge) {{
      // Highlight candidate edge to contract
      const [hu, hv] = svgId === "svg-thm-a" ? [0, 3] : [0, 1];
      svg.appendChild(el("line", {{ x1: pos[hu][0], y1: pos[hu][1], x2: pos[hv][0], y2: pos[hv][1], stroke: "#dc2626", "stroke-width": 3, "stroke-dasharray": "5,3" }}));
    }}
    keepNodes.forEach(u => {{
      const isMerged = contractedEdge && u === contractedEdge[0];
      svg.appendChild(el("circle", {{
        cx: pos[u][0], cy: pos[u][1], r: isMerged ? 11 : 8.5,
        fill: isMerged ? "#dc2626" : "#2563eb", stroke: "#ffffff", "stroke-width": 2
      }}));
      svg.appendChild(el("text", {{ x: pos[u][0], y: pos[u][1] + 4, "text-anchor": "middle", fill: "#ffffff", "font-size": 10.5, "font-weight": 700, "font-family": "var(--font-mono)" }}, isMerged ? "u+v" : String(u)));
    }});
  }};

  const posA = {{ 0:[65,40], 1:[65,100], 2:[65,160], 3:[195,40], 4:[195,100], 5:[195,160] }};
  const posB = {{ 0:[75,40], 1:[40,145], 2:[110,145], 3:[185,40], 4:[150,145], 5:[220,145] }};

  drawMini("svg-thm-a", gA.edges, posA, thmStep === 1 ? [0, 3] : null);
  drawMini("svg-thm-b", gB.edges, posB, thmStep === 1 ? [0, 1] : null);

  if (thmStep === 0) {{
    document.getElementById("thm-tag-a").textContent = "n=6";
    document.getElementById("thm-tag-b").textContent = "n=6";
    document.getElementById("thm-sp-a").textContent = gA.raw_spread.toFixed(4);
    document.getElementById("thm-sp-b").textContent = gB.raw_spread.toFixed(4);
    document.getElementById("thm-delta").textContent = "\u0394 = 0.0000 (blind!)";
    document.getElementById("thm-delta").style.color = "#b91c1c";
  }} else {{
    document.getElementById("thm-tag-a").textContent = "n=5";
    document.getElementById("thm-tag-b").textContent = "n=5";
    document.getElementById("thm-sp-a").textContent = gA.mean_1step_contraction_spread.toFixed(4);
    document.getElementById("thm-sp-b").textContent = gB.mean_1step_contraction_spread.toFixed(4);
    document.getElementById("thm-delta").textContent = `\u0394 = +${{t3.after_1_contraction_diff.toFixed(4)}} (SEPARATED!)`;
    document.getElementById("thm-delta").style.color = "#166534";
  }}
}}

document.getElementById("thm-raw").addEventListener("click", () => {{
  thmStep = 0;
  document.getElementById("thm-raw").classList.add("active-toggle");
  document.getElementById("thm-c1").classList.remove("active-toggle");
  renderThm3();
}});
document.getElementById("thm-c1").addEventListener("click", () => {{
  thmStep = 1;
  document.getElementById("thm-c1").classList.add("active-toggle");
  document.getElementById("thm-raw").classList.remove("active-toggle");
  renderThm3();
}});

function renderSeedsChart() {{
  const svg = document.getElementById("svg-seeds");
  svg.innerHTML = "";
  const W = 560, H = 175, pad = {{ l: 42, r: 16, t: 16, b: 30 }};
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
  const sx = i => pad.l + (i / 9) * pw;
  const sy = v => pad.t + ph - ((v - 0.05) / 0.48) * ph;

  for (const yv of [0.1, 0.2, 0.3, 0.4, 0.5]) {{
    svg.appendChild(el("line", {{ x1: pad.l, y1: sy(yv), x2: W - pad.r, y2: sy(yv), stroke: "#e2e8f0" }}));
    svg.appendChild(el("text", {{ x: pad.l - 6, y: sy(yv) + 4, "text-anchor": "end", fill: "#64748b", "font-size": 10.5, "font-family": "var(--font-mono)" }}, yv.toFixed(1)));
  }}
  // 0.35 falsification floor
  svg.appendChild(el("line", {{ x1: pad.l, y1: sy(0.35), x2: W - pad.r, y2: sy(0.35), stroke: "#dc2626", "stroke-dasharray": "5,3", "stroke-width": 1.3 }}));
  svg.appendChild(el("text", {{ x: pad.l + 6, y: sy(0.35) - 5, "text-anchor": "start", fill: "#b91c1c", "font-size": 10.5, "font-weight": 600 }}, "Falsification floor (0.35)"));

  const rows = DATA.multiseed_per_seed;
  [["dc", "#2563eb", "DivCurves"], ["spk", "#d97706", "SP Kernel"], ["feather", "#059669", "FEATHER"]].forEach(([key, col, lbl]) => {{
    const pts = rows.map((r, i) => `${{sx(i).toFixed(1)}},${{sy(r[key]).toFixed(1)}}`).join(" ");
    svg.appendChild(el("polyline", {{ points: pts, fill: "none", stroke: col, "stroke-width": 2.2 }}));
    rows.forEach((r, i) => {{
      svg.appendChild(el("circle", {{ cx: sx(i), cy: sy(r[key]), r: 3.6, fill: col }}));
    }});
    const last = rows[rows.length - 1];
    svg.appendChild(el("text", {{ x: sx(9) - 4, y: sy(last[key]) - 6, "text-anchor": "end", fill: col, "font-size": 10.5, "font-weight": 700 }}, lbl));
  }});

  rows.forEach((r, i) => {{
    svg.appendChild(el("text", {{ x: sx(i), y: H - 10, "text-anchor": "middle", fill: "#64748b", "font-size": 10.5, "font-family": "var(--font-mono)" }}, `S${{i}}`));
  }});
}}

// Initial render
renderLab1();
renderLab2();
renderThm3();
renderSeedsChart();
</script>
</body>
</html>
"""
    (ROOT / "index.html").write_text(html)
    print(f"Wrote {ROOT / 'index.html'} ({len(html):,} bytes)")


if __name__ == "__main__":
    build()
