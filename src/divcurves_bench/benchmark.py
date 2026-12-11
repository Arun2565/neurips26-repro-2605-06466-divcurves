"""Benchmark graph generator and Hugging Face dataset I/O for arXiv:2605.06466 (Table 1 / App. D.2.1)."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np

DEFAULT_MODEL_PARAMS: Dict[str, Dict[str, Any]] = {
    "ER": {"p": 0.75},
    "RPG": {"p_in": 0.9, "p_out": 0.1, "props": [1 / 3, 1 / 3]},
    "SBM": {"p_in": 0.8, "p_out": 0.05, "blocks": [1 / 4, 1 / 4, 1 / 4]},
    "RG": {"r": 0.25},
}

MODEL_DISPLAY_NAMES: Dict[str, str] = {
    "ER": "Erdős–Rényi (p=0.75)",
    "RPG": "Random Partition (3 blocks, 0.9/0.1)",
    "SBM": "Stochastic Block Model (4 blocks, 0.8/0.05)",
    "RG": "Random Geometric (r=0.25)",
}

MODEL_ORDER: Tuple[str, ...] = ("ER", "RPG", "SBM", "RG")


@dataclass
class GraphBenchmark:
    """Container for a size-varying synthetic graph distribution benchmark."""

    graphs: List[nx.Graph]
    labels: np.ndarray
    model_names: List[str]
    n_nodes: np.ndarray
    metadata: List[Dict[str, Any]]
    seed_np: int
    seed_py: int

    def __len__(self) -> int:
        return len(self.graphs)

    @property
    def max_nodes(self) -> int:
        return int(np.max(self.n_nodes))


def graph_to_edge_lists(G: nx.Graph) -> Tuple[List[int], List[int]]:
    """Serialize an undirected NetworkX graph (integer nodes 0..n-1) to (src, dst) lists."""
    src: List[int] = []
    dst: List[int] = []
    for u, v in G.edges():
        src.append(int(u))
        dst.append(int(v))
    return src, dst


def edge_lists_to_graph(num_nodes: int, src: Sequence[int], dst: Sequence[int]) -> nx.Graph:
    """Reconstruct a NetworkX graph with dummy node feature=1 (matching upstream)."""
    G = nx.Graph()
    G.add_nodes_from(range(int(num_nodes)))
    for u, v in zip(src, dst):
        G.add_edge(int(u), int(v))
    nx.set_node_attributes(G, 1, name="feature")
    return G


def _compute_graph_stats(G: nx.Graph) -> Dict[str, Any]:
    n = G.number_of_nodes()
    m = G.number_of_edges()
    comps = list(nx.connected_components(G))
    n_comp = len(comps)
    avg_clust = float(nx.average_clustering(G)) if n > 0 else 0.0
    density = float(nx.density(G)) if n > 1 else 0.0
    diameters = [nx.diameter(G.subgraph(c)) for c in comps]
    max_diam = int(max(diameters)) if diameters else 0
    avg_sp_vals = []
    for c in comps:
        if len(c) > 1:
            avg_sp_vals.append(nx.average_shortest_path_length(G.subgraph(c)))
        else:
            avg_sp_vals.append(0.0)
    avg_sp = float(np.mean(avg_sp_vals)) if avg_sp_vals else 0.0
    return {
        "num_nodes": int(n),
        "num_edges": int(m),
        "num_components": int(n_comp),
        "avg_clustering": avg_clust,
        "density": density,
        "max_diameter": max_diam,
        "avg_shortest_path": avg_sp,
    }


def generate_benchmark(
    n_range: Tuple[int, int] = (10, 30),
    n_graphs: int = 3,
    seed_np: int = 43,
    seed_py: int = 314,
    reset_seed_per_model: bool = True,
) -> GraphBenchmark:
    """Generate the 240-graph ER/RPG/SBM/RG benchmark from Table 1 / App. D.2.1.

    Note on exact upstream parity:
        In ``aidos-lab/diversity_curves`` (``diversity_curves/simulate.py``),
        ``simulate_graphs_kwargs`` resets ``np.random.seed(43); random.seed(314)``
        at the start of each model call. Setting ``reset_seed_per_model=True``
        with ``seed_np=43, seed_py=314`` reproduces the exact 240 graphs of
        Table 1 and Table S.1 graph-for-graph.
    """
    n_low, n_high = n_range
    nodes_range = range(n_low, n_high)

    graphs: List[nx.Graph] = []
    labels: List[int] = []
    model_names: List[str] = []
    n_nodes_list: List[int] = []
    metadata: List[Dict[str, Any]] = []

    if not reset_seed_per_model:
        np.random.seed(seed_np)
        random.seed(seed_py)

    gid = 0
    for model_idx, model in enumerate(MODEL_ORDER):
        if reset_seed_per_model:
            np.random.seed(seed_np)
            random.seed(seed_py)

        params = DEFAULT_MODEL_PARAMS[model]
        for j in nodes_range:
            for rep in range(n_graphs):
                if model == "ER":
                    G = nx.erdos_renyi_graph(n=j, p=params["p"])
                elif model == "RPG":
                    sizes = [int(np.floor(j * prop)) for prop in params["props"]]
                    sizes.append(j - int(np.sum(sizes)))
                    G = nx.random_partition_graph(
                        sizes=sizes, p_in=params["p_in"], p_out=params["p_out"]
                    )
                elif model == "SBM":
                    sizes = [int(np.floor(j * b)) for b in params["blocks"]]
                    sizes.append(j - int(np.sum(sizes)))
                    p_in, p_out = params["p_in"], params["p_out"]
                    probs = np.diag([p_in] * (len(params["blocks"]) + 1))
                    probs[probs == 0] = p_out
                    G = nx.stochastic_block_model(sizes, probs.tolist())
                elif model == "RG":
                    G = nx.random_geometric_graph(n=j, radius=params["r"])
                else:
                    raise ValueError(f"Unknown model {model}")

                # Keep exact upstream node attribute convention
                nx.set_node_attributes(G, 1, name="feature")
                stats = _compute_graph_stats(G)
                graphs.append(G)
                labels.append(model_idx)
                model_names.append(model)
                n_nodes_list.append(G.number_of_nodes())
                metadata.append(
                    {
                        "graph_id": gid,
                        "model": model,
                        "model_display": MODEL_DISPLAY_NAMES[model],
                        "label": model_idx,
                        "repeat_idx": rep,
                        "params_json": json.dumps(params, sort_keys=True),
                        **stats,
                    }
                )
                gid += 1

    return GraphBenchmark(
        graphs=graphs,
        labels=np.asarray(labels, dtype=int),
        model_names=model_names,
        n_nodes=np.asarray(n_nodes_list, dtype=int),
        metadata=metadata,
        seed_np=seed_np,
        seed_py=seed_py,
    )


def load_hf_benchmark(
    repo_id: str = "Arunvarma2565/diversity-curves-graph-benchmark",
    split: str = "train",
) -> Tuple[GraphBenchmark, Dict[str, np.ndarray]]:
    """Load the 240-graph benchmark and all precomputed embeddings from Hugging Face."""
    from datasets import load_dataset

    ds = load_dataset(repo_id, name="graphs", split=split)
    graphs: List[nx.Graph] = []
    labels: List[int] = []
    model_names: List[str] = []
    n_nodes: List[int] = []
    metadata: List[Dict[str, Any]] = []

    emb_cols = [c for c in ds.column_names if c.startswith(("diversity_curve_", "spread_function_", "emb_"))]
    precomputed: Dict[str, List[Any]] = {c: [] for c in emb_cols}

    for row in ds:
        G = edge_lists_to_graph(row["num_nodes"], row["edge_index_src"], row["edge_index_dst"])
        graphs.append(G)
        labels.append(int(row["label"]))
        model_names.append(str(row["model"]))
        n_nodes.append(int(row["num_nodes"]))
        metadata.append(
            {
                "graph_id": int(row["graph_id"]),
                "model": str(row["model"]),
                "label": int(row["label"]),
                "num_nodes": int(row["num_nodes"]),
                "num_edges": int(row["num_edges"]),
                "num_components": int(row["num_components"]),
                "avg_clustering": float(row["avg_clustering"]),
                "density": float(row["density"]),
                "params_json": str(row["params_json"]),
            }
        )
        for c in emb_cols:
            precomputed[c].append(row[c])

    bench = GraphBenchmark(
        graphs=graphs,
        labels=np.asarray(labels, dtype=int),
        model_names=model_names,
        n_nodes=np.asarray(n_nodes, dtype=int),
        metadata=metadata,
        seed_np=43,
        seed_py=314,
    )
    precomputed_np = {k: np.asarray(v, dtype=float) for k, v in precomputed.items()}
    return bench, precomputed_np
