"""Self-contained implementation of Metric Spread, Edge-Contraction Coarsening,
Node-Duplicating Upsampling, and Diversity Curves (arXiv:2605.06466, Algorithm 1).

Exact mathematical & algorithmic parity with ``aidos-lab/diversity_curves``
(commit dae5d89f) and ``magnipy`` (commit 006af508), with zero hidden state.
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np


def shortest_path_distance_matrix(G: nx.Graph) -> np.ndarray:
    """All-pairs shortest-path distance matrix on a connected component (or full graph)."""
    nodes = list(G.nodes())
    n = len(nodes)
    idx = {u: i for i, u in enumerate(nodes)}
    D = np.full((n, n), np.inf, dtype=float)
    np.fill_diagonal(D, 0.0)
    for u, lengths in nx.all_pairs_shortest_path_length(G):
        iu = idx[u]
        for v, dist in lengths.items():
            D[iu, idx[v]] = float(dist)
    return D


def compute_spread_weights(G: nx.Graph, t: float = 1.0) -> Tuple[float, Dict[Any, float]]:
    """Compute graph spread Div(tG) and per-node spread weights w_x = 1 / sum_y exp(-t d(x,y)).

    Disconnected components are evaluated separately and summed (identical to
    d(x,y)=inf across components, where exp(-inf)=0).
    """
    if G.number_of_nodes() == 0:
        return 0.0, {}
    total = 0.0
    weights: Dict[Any, float] = {}
    for comp in nx.connected_components(G):
        sub = G.subgraph(comp)
        nodes = list(sub.nodes())
        if len(nodes) == 1:
            weights[nodes[0]] = 1.0
            total += 1.0
            continue
        D = shortest_path_distance_matrix(sub)
        Z = np.exp(-float(t) * D)
        row_sums = Z.sum(axis=1)
        w = 1.0 / row_sums
        for node, wval in zip(nodes, w):
            weights[node] = float(wval)
        total += float(w.sum())
    return total, weights


def compute_spread(G: nx.Graph, t: float = 1.0) -> float:
    """Compute structural diversity (spread) Div(tG) = sum_x 1 / sum_y exp(-t d(x,y))."""
    val, _ = compute_spread_weights(G, t=t)
    return val


def compute_spread_function(G: nx.Graph, ts: Sequence[float]) -> np.ndarray:
    """Compute Willerton's spread function Div(tG) across scaling parameters t."""
    if G.number_of_nodes() == 0:
        return np.zeros(len(ts), dtype=float)
    ts_arr = np.asarray(ts, dtype=float)
    out = np.zeros(len(ts_arr), dtype=float)
    for comp in nx.connected_components(G):
        sub = G.subgraph(comp)
        if sub.number_of_nodes() == 1:
            out += 1.0
            continue
        D = shortest_path_distance_matrix(sub)
        for k, t in enumerate(ts_arr):
            Z = np.exp(-float(t) * D)
            out[k] += float(np.sum(1.0 / Z.sum(axis=1)))
    return out


def _get_upsample_nodes(G: nx.Graph, target_n: int) -> List[Any]:
    """Select (target_n - |G|) nodes with balanced multiplicity (diff <= 1), matching upstream."""
    n_orig = G.number_of_nodes()
    if target_n <= n_orig:
        return []
    diff = target_n - n_orig
    n_rep = diff // n_orig
    n_mod = diff % n_orig
    nodes = list(G.nodes())
    sampled: List[Any] = []
    for _ in range(n_rep):
        sampled.extend(list(np.random.permutation(nodes)))
    if n_mod > 0:
        sampled.extend(list(np.random.choice(nodes, size=n_mod, replace=False)))
    return sampled


def _upsample_one_node(G: nx.Graph, node: Any, new_name: Any) -> nx.Graph:
    """Duplicate `node` as `new_name`, connected to all neighbors of `node` and `node` itself."""
    G_up = G.copy()
    G_up.add_node(new_name, feature=G.nodes[node].get("feature", 1))
    for nbr in G.neighbors(node):
        G_up.add_edge(new_name, nbr)
    G_up.add_edge(new_name, node)
    return G_up


def _contract_edge_inplace(G: nx.Graph, node_a: Any, node_b: Any) -> None:
    """Contract edge (node_a, node_b) into node_a without self-loops or multi-edges."""
    neighbors_a = set(G.neighbors(node_a)) - {node_b}
    neighbors_b = set(G.neighbors(node_b)) - {node_a}
    for nbr in neighbors_b.difference(neighbors_a):
        G.add_edge(node_a, nbr)
    G.remove_node(node_b)


def _single_coarsening_pass(
    G: nx.Graph,
    n_steps: int,
    t: float = 1.0,
    upsample_to: Optional[int] = None,
    compute_at: Optional[set] = None,
    scores_method: str = "random",
    record_graphs: bool = False,
) -> Tuple[nx.Graph, List[int], List[float], List[Dict[str, Any]]]:
    """One matching pass of mag_edge_pooling (exact upstream edge-selection logic)."""
    n = G.number_of_nodes()
    min_card = min(compute_at) if compute_at is not None else 1
    this_graph = G.copy()

    cardinalities: List[int] = []
    spreads: List[float] = []
    snapshots: List[Dict[str, Any]] = []

    # 1. Upsampling phase (only called on pass 0 when upsample_to > n)
    if upsample_to is not None and n < upsample_to:
        up_nodes = _get_upsample_nodes(this_graph, upsample_to)
        G_up = this_graph.copy()
        for k, node in enumerate(up_nodes):
            new_label = f"{k}_upsample_new"
            G_up = _upsample_one_node(G_up, node, new_label)
            cur_n = G_up.number_of_nodes()
            if compute_at is None or cur_n in compute_at:
                val, w = compute_spread_weights(G_up, t=t)
                cardinalities.append(cur_n)
                spreads.append(val)
                if record_graphs:
                    snapshots.append(
                        {
                            "n": cur_n,
                            "op": "upsample",
                            "source_node": str(node),
                            "new_node": new_label,
                            "spread": val,
                            "weights": {str(kk): vv for kk, vv in w.items()},
                            "nodes": [str(u) for u in G_up.nodes()],
                            "edges": [[str(u), str(v)] for u, v in G_up.edges()],
                        }
                    )

    # 2. Original cardinality
    if compute_at is None or n in compute_at:
        val0, w0 = compute_spread_weights(this_graph, t=t)
        cardinalities.append(n)
        spreads.append(val0)
        if record_graphs:
            snapshots.append(
                {
                    "n": n,
                    "op": "original",
                    "spread": val0,
                    "weights": {str(kk): vv for kk, vv in w0.items()},
                    "nodes": [str(u) for u in this_graph.nodes()],
                    "edges": [[str(u), str(v)] for u, v in this_graph.edges()],
                }
            )

    # 3. Score edges
    edges = list(this_graph.edges())
    if scores_method == "random":
        scores = np.random.rand(len(edges)).tolist()
    elif scores_method == "spread_diff":
        base_spread = compute_spread(this_graph, t=t)
        scores = []
        for u, v in edges:
            g_tmp = this_graph.copy()
            _contract_edge_inplace(g_tmp, u, v)
            scores.append(abs(base_spread - compute_spread(g_tmp, t=t)))
    else:
        raise ValueError(f"Unsupported scores_method={scores_method!r}")

    steps_todo = min(n_steps, len(scores))
    order = np.argsort(scores).flatten().astype(int).tolist()
    scores = [scores[i] for i in order]
    edges = [edges[i] for i in order]

    for step_idx in range(steps_todo):
        min_indices = np.flatnonzero(np.isclose(scores, scores[0], rtol=1e-8, atol=1e-12))
        chosen_idx = random.choice(min_indices)
        node_a, node_b = edges[chosen_idx]
        scores.pop(chosen_idx)
        edges.pop(chosen_idx)

        _contract_edge_inplace(this_graph, node_a, node_b)
        cur_n = this_graph.number_of_nodes()

        if compute_at is None or cur_n in compute_at:
            val, w = compute_spread_weights(this_graph, t=t)
            cardinalities.append(cur_n)
            spreads.append(val)
            if record_graphs:
                snapshots.append(
                    {
                        "n": cur_n,
                        "op": "contract",
                        "contracted_edge": [str(node_a), str(node_b)],
                        "spread": val,
                        "weights": {str(kk): vv for kk, vv in w.items()},
                        "nodes": [str(u) for u in this_graph.nodes()],
                        "edges": [[str(u), str(v)] for u, v in this_graph.edges()],
                    }
                )

        if this_graph.number_of_edges() == 0 or this_graph.number_of_edges() < min_card:
            break

        # Non-adjacent matching constraint (exact upstream behavior)
        new_edges, new_scores = [], []
        for idx_e, edge in enumerate(edges):
            if (node_a in edge) or (node_b in edge):
                continue
            new_edges.append(edge)
            new_scores.append(scores[idx_e])
        edges, scores = new_edges, new_scores

        if len(edges) == 0 and step_idx < steps_todo - 1:
            break

    return this_graph, cardinalities, spreads, snapshots


def compute_diversity_curve(
    G: nx.Graph,
    max_scale: int,
    n_repeats: int = 3,
    t: float = 1.0,
    scales: Optional[Sequence[int]] = None,
    scores_method: str = "random",
    interpolate: bool = True,
    seed_offset: int = 0,
) -> np.ndarray:
    """Compute the Diversity Curve vector DivCurve(G) across scales 1..max_scale (or `scales`).

    Matches upstream ``get_mag_graphs`` + ``get_funs_df`` + linear interpolation
    when ``scales is None``, ``n_repeats=3``, ``scores_method='random'``, ``seed_offset=0``.
    """
    target_scales = list(range(1, max_scale + 1)) if scales is None else sorted(int(s) for s in scales)
    compute_at = None if scales is None else set(target_scales)
    min_card = min(target_scales) if scales is not None else 2

    accum: Dict[int, List[float]] = {}
    n_orig = G.number_of_nodes()

    for rep in range(n_repeats):
        np.random.seed(seed_offset + rep)
        this_graph = G.copy()
        n_steps_total = n_orig
        n_nodes_now = this_graph.number_of_nodes() + 1
        pass_idx = 0

        while (
            this_graph.number_of_nodes() > (n_orig + 1 - n_steps_total)
            and this_graph.number_of_edges() > 0
            and this_graph.number_of_nodes() >= min_card
            and this_graph.number_of_nodes() < n_nodes_now
        ):
            n_nodes_now = this_graph.number_of_nodes()
            to_do = n_steps_total - (n_orig - n_nodes_now)
            this_graph, cards, sps, _ = _single_coarsening_pass(
                this_graph,
                n_steps=to_do,
                t=t,
                upsample_to=max_scale if pass_idx == 0 else None,
                compute_at=compute_at,
                scores_method=scores_method,
                record_graphs=False,
            )
            pass_idx += 1
            for c, s in zip(cards, sps):
                accum.setdefault(c, []).append(float(s))

    # Build vector indexed by target_scales; enforce DivCurve(G)_1 = 1.0
    vec = np.full(len(target_scales), np.nan, dtype=float)
    for idx_s, s in enumerate(target_scales):
        if s == 1:
            vec[idx_s] = 1.0
        elif s in accum:
            vec[idx_s] = float(np.mean(accum[s]))

    if interpolate and np.isnan(vec).any():
        valid = ~np.isnan(vec)
        if valid.any():
            x_all = np.asarray(target_scales, dtype=float)
            vec = np.interp(x_all, x_all[valid], vec[valid])

    return vec


def trace_coarsening_trajectory(
    G: nx.Graph,
    max_scale: int = 29,
    seed: int = 0,
    t: float = 1.0,
) -> Dict[int, Dict[str, Any]]:
    """Record one complete coarsening + upsampling trajectory with graph topologies & node spread weights.

    Used by the interactive Best Explainer Space so readers can scrub k = 1..29
    and watch actual benchmark graphs contract and upsample in real time.
    """
    np.random.seed(seed)
    random.seed(seed + 17)
    this_graph = G.copy()
    n_orig = G.number_of_nodes()
    n_steps_total = n_orig
    n_nodes_now = n_orig + 1
    pass_idx = 0
    by_n: Dict[int, Dict[str, Any]] = {}

    while (
        this_graph.number_of_nodes() > (n_orig + 1 - n_steps_total)
        and this_graph.number_of_edges() > 0
        and this_graph.number_of_nodes() >= 2
        and this_graph.number_of_nodes() < n_nodes_now
    ):
        n_nodes_now = this_graph.number_of_nodes()
        to_do = n_steps_total - (n_orig - n_nodes_now)
        this_graph, _, _, snaps = _single_coarsening_pass(
            this_graph,
            n_steps=to_do,
            t=t,
            upsample_to=max_scale if pass_idx == 0 else None,
            compute_at=None,
            scores_method="random",
            record_graphs=True,
        )
        pass_idx += 1
        for snap in snaps:
            if snap["n"] not in by_n:
                by_n[snap["n"]] = snap

    # Add cardinality 1 anchor (Theorem 2: DivCurve_1 = 1.0)
    by_n[1] = {
        "n": 1,
        "op": "anchor",
        "spread": 1.0,
        "weights": {"0": 1.0},
        "nodes": ["0"],
        "edges": [],
    }
    return by_n
