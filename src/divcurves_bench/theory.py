"""Programmatic checks for Theorems 1, 2, and 3 of arXiv:2605.06466."""

from __future__ import annotations

from typing import Any, Dict, List

import networkx as nx
import numpy as np

from .coarsening import compute_diversity_curve, compute_spread, _contract_edge_inplace


def _exact_mean_spread_after_one_contraction(G: nx.Graph, t: float = 1.0) -> float:
    """Exact mean spread over ALL single-edge contractions {G/e : e in E(G)}."""
    vals = []
    for u, v in G.edges():
        Gc = G.copy()
        _contract_edge_inplace(Gc, u, v)
        vals.append(compute_spread(Gc, t=t))
    return float(np.mean(vals))


def verify_theorem1_isomorphism() -> Dict[str, Any]:
    """Theorem 1: Isomorphic graphs have identical exact diversity curves over all contractions."""
    G = nx.house_graph()  # 5 nodes, 6 edges
    perm = {0: 3, 1: 0, 2: 4, 3: 1, 4: 2}
    H = nx.relabel_nodes(G, perm)
    sp_G, sp_H = compute_spread(G), compute_spread(H)
    c1_G = _exact_mean_spread_after_one_contraction(G)
    c1_H = _exact_mean_spread_after_one_contraction(H)
    return {
        "theorem": "Theorem 1 (Isomorphism Invariance)",
        "spread_G": sp_G,
        "spread_H": sp_H,
        "spread_abs_diff": abs(sp_G - sp_H),
        "exact_1step_G": c1_G,
        "exact_1step_H": c1_H,
        "exact_1step_abs_diff": abs(c1_G - c1_H),
        "passed": abs(sp_G - sp_H) < 1e-12 and abs(c1_G - c1_H) < 1e-12,
    }


def verify_theorem2_components() -> Dict[str, Any]:
    """Theorem 2: Graphs with c connected components satisfy DivCurve_i = i for i <= c
    and DivCurve_{c+1} = c - 1 + 2 / (1 + e^-1) != c + 1.
    """
    G = nx.disjoint_union(nx.complete_graph(5), nx.cycle_graph(6))  # c = 2 components, n = 11
    H = nx.disjoint_union(nx.path_graph(4), nx.star_graph(6))       # c = 2 components, n = 11
    c = 2
    dc_G = compute_diversity_curve(G, max_scale=11, n_repeats=5)
    dc_H = compute_diversity_curve(H, max_scale=11, n_repeats=5)
    expected_c_plus_1 = (c - 1) + 2.0 / (1.0 + np.exp(-1.0))  # K_2 + (c-1) isolated nodes
    err_G_c = abs(dc_G[c - 1] - c)
    err_H_c = abs(dc_H[c - 1] - c)
    err_G_c1 = abs(dc_G[c] - expected_c_plus_1)
    err_H_c1 = abs(dc_H[c] - expected_c_plus_1)
    return {
        "theorem": "Theorem 2 (Connected-Component Collapse)",
        "c": c,
        "dc_G_at_1_to_4": [float(x) for x in dc_G[:4]],
        "dc_H_at_1_to_4": [float(x) for x in dc_H[:4]],
        "expected_at_c": float(c),
        "expected_at_c_plus_1": float(expected_c_plus_1),
        "max_error": float(max(err_G_c, err_H_c, err_G_c1, err_H_c1)),
        "passed": bool(max(err_G_c, err_H_c, err_G_c1, err_H_c1) < 1e-12),
    }


def verify_theorem3_expressivity() -> Dict[str, Any]:
    """Theorem 3: Find concrete non-isomorphic graphs with identical raw spread Div(G)
    that are strictly separated by their 1-step edge-contraction diversity curves.

    Example: Every 2-regular / distance-regular or same-distance-distribution pair, e.g.:
    On 6 nodes: two non-isomorphic 3-regular graphs — K_{3,3} (complete bipartite) vs.
    the Triangular Prism graph (C_3 x K_2). Let's check their raw spreads and all-contraction spreads!
    Also check the 4-regular / Shrikhande vs Rook's 4x4, or search small 6-node graphs with identical spread!
    """
    # Check 6-node graphs with identical raw spread (exact distance-multiset match):
    # Every regular graph of degree d and diameter 2 has IDENTICAL spread!
    # Because for every node x, there is 1 node at d=0, d nodes at d=1, and (n-1-d) nodes at d=2!
    # Wait: K_{3,3} is 3-regular, diameter 2 (1+3+2=6). Triangular prism is 3-regular, diameter 2 (1+3+2=6)!!
    G_a = nx.complete_bipartite_graph(3, 3)  # K_{3,3}, 6 nodes, 9 edges, 3-regular, diam=2
    G_b = nx.circular_ladder_graph(3)        # Triangular prism, 6 nodes, 9 edges, 3-regular, diam=2

    sp_a = compute_spread(G_a)
    sp_b = compute_spread(G_b)
    c1_a = _exact_mean_spread_after_one_contraction(G_a)
    c1_b = _exact_mean_spread_after_one_contraction(G_b)

    # Full exact contraction distributions at 1 step
    step1_a = []
    for u, v in G_a.edges():
        gt = G_a.copy()
        _contract_edge_inplace(gt, u, v)
        step1_a.append(compute_spread(gt))
    step1_b = []
    for u, v in G_b.edges():
        gt = G_b.copy()
        _contract_edge_inplace(gt, u, v)
        step1_b.append(compute_spread(gt))

    return {
        "theorem": "Theorem 3 (Edge Contraction Strictly Increases Expressivity)",
        "graph_A": {
            "name": "K_{3,3} (Complete Bipartite)",
            "num_nodes": G_a.number_of_nodes(),
            "num_edges": G_a.number_of_edges(),
            "nodes": [int(u) for u in G_a.nodes()],
            "edges": [[int(u), int(v)] for u, v in G_a.edges()],
            "raw_spread": float(sp_a),
            "mean_1step_contraction_spread": float(c1_a),
            "all_1step_spreads": [float(x) for x in sorted(step1_a)],
        },
        "graph_B": {
            "name": "Triangular Prism (C_3 x K_2)",
            "num_nodes": G_b.number_of_nodes(),
            "num_edges": G_b.number_of_edges(),
            "nodes": [int(u) for u in G_b.nodes()],
            "edges": [[int(u), int(v)] for u, v in G_b.edges()],
            "raw_spread": float(sp_b),
            "mean_1step_contraction_spread": float(c1_b),
            "all_1step_spreads": [float(x) for x in sorted(step1_b)],
        },
        "raw_spread_diff": float(abs(sp_a - sp_b)),
        "after_1_contraction_diff": float(abs(c1_a - c1_b)),
        "passed": bool(abs(sp_a - sp_b) < 1e-12 and abs(c1_a - c1_b) > 1e-3),
    }
