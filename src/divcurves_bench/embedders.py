"""Unified graph representation API covering Diversity Curves and all 6 baseline families
from Limbeck et al. (arXiv:2605.06466, Table 1 / Table S.1).
"""

from __future__ import annotations

import collections
import importlib
import random
import sys
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import networkx as nx
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import MDS

from .coarsening import compute_diversity_curve, compute_spread_function


@dataclass
class Representation:
    """Unified output returned by every BaseGraphEmbedder.fit_transform()."""

    name: str
    family: str
    kind: str  # "vector" or "distance"
    embeddings: Optional[np.ndarray] = None  # shape (N, D) for vector representations
    distance_matrix: Optional[np.ndarray] = None  # shape (N, N) for kernel/distance methods
    mds_2d: Optional[np.ndarray] = None  # optional 2D projection (PCA for vectors, MDS for distances)
    runtime_sec: float = 0.0
    params: Optional[Dict[str, Any]] = None


class BaseGraphEmbedder(ABC):
    """Unified scikit-learn-style base class for all graph-level embedders."""

    name: str = "base"
    family: str = "base"

    @abstractmethod
    def fit_transform(self, graphs: Sequence[nx.Graph]) -> Representation:
        """Compute graph-level representations for a list of NetworkX graphs."""

    def get_params(self) -> Dict[str, Any]:
        return dict(self.__dict__)


# ---------------------------------------------------------------------------
# 0. Diversity Curves & Spread Function (Paper Method + Scale Ablation)
# ---------------------------------------------------------------------------


class DiversityCurvesEmbedder(BaseGraphEmbedder):
    """Shortest-path Diversity Curves (Algorithm 1, arXiv:2605.06466)."""

    family = "Diversity Curves"

    def __init__(
        self,
        max_scale: Optional[int] = None,
        n_repeats: int = 3,
        scales: Optional[Sequence[int]] = None,
        t: float = 1.0,
        scores_method: str = "random",
        apply_pca: bool = False,
        n_pca_components: int = 2,
        name: Optional[str] = None,
    ) -> None:
        self.max_scale = max_scale
        self.n_repeats = n_repeats
        self.scales = list(scales) if scales is not None else None
        self.t = t
        self.scores_method = scores_method
        self.apply_pca = apply_pca
        self.n_pca_components = n_pca_components
        self.name = name or (
            "Diversity Curves (SP, PCA-2)" if apply_pca else "Diversity Curves (Shortest Path)"
        )

    def fit_transform(self, graphs: Sequence[nx.Graph]) -> Representation:
        import time

        t0 = time.perf_counter()
        max_s = self.max_scale or max(g.number_of_nodes() for g in graphs)
        curves = np.vstack(
            [
                compute_diversity_curve(
                    g,
                    max_scale=max_s,
                    n_repeats=self.n_repeats,
                    t=self.t,
                    scales=self.scales,
                    scores_method=self.scores_method,
                    interpolate=True,
                )
                for g in graphs
            ]
        )
        pca_2d = PCA(n_components=min(self.n_pca_components, curves.shape[1])).fit_transform(curves)
        emb = pca_2d if self.apply_pca else curves
        return Representation(
            name=self.name,
            family=self.family,
            kind="vector",
            embeddings=emb,
            mds_2d=pca_2d,
            runtime_sec=time.perf_counter() - t0,
            params={
                "max_scale": max_s,
                "n_repeats": self.n_repeats,
                "scales": self.scales,
                "t": self.t,
                "scores_method": self.scores_method,
                "apply_pca": self.apply_pca,
            },
        )


class SpreadFunctionEmbedder(BaseGraphEmbedder):
    """Willerton's scale-factor Spread Function without coarsening (Table S.1 ablation)."""

    family = "Diversity Function"

    def __init__(self, t_min: float = 1.0, t_max: float = 5.0, n_ts: int = 20) -> None:
        self.t_min = t_min
        self.t_max = t_max
        self.n_ts = n_ts
        self.name = "Spread Function (Shortest Path)"

    def fit_transform(self, graphs: Sequence[nx.Graph]) -> Representation:
        import time

        t0 = time.perf_counter()
        ts = np.linspace(self.t_min, self.t_max, self.n_ts)
        X = np.vstack([compute_spread_function(g, ts) for g in graphs])
        pca_2d = PCA(n_components=2).fit_transform(X)
        return Representation(
            name=self.name,
            family=self.family,
            kind="vector",
            embeddings=X,
            mds_2d=pca_2d,
            runtime_sec=time.perf_counter() - t0,
            params={"t_min": self.t_min, "t_max": self.t_max, "n_ts": self.n_ts},
        )


# ---------------------------------------------------------------------------
# Baseline Family 1: Graph Kernels (GraKel)
# ---------------------------------------------------------------------------


class KernelEmbedder(BaseGraphEmbedder):
    """Graph Kernels via GraKel (Shortest Path, WL-OA, WL, Core Framework, Pyramid Match, NH)."""

    family = "Kernel"

    DISPLAY_NAMES = {
        "shortest_path": "Kernel Shortest Path",
        "weisfeiler_lehman_optimal_assignment": "Kernel WL Optimal Assignment",
        "weisfeiler_lehman": "Kernel WL",
        "core_framework": "Kernel Core Framework",
        "pyramid_match": "Kernel Pyramid Match",
        "neighborhood_hash": "Kernel Neighbourhood Hash",
    }

    def __init__(
        self,
        kernel_name: str = "shortest_path",
        normalize: bool = True,
        return_mds: bool = False,
        mds_seed: Optional[int] = None,
    ) -> None:
        self.kernel_name = kernel_name
        self.normalize = normalize
        self.return_mds = return_mds
        self.mds_seed = mds_seed
        base = self.DISPLAY_NAMES.get(kernel_name, f"Kernel {kernel_name}")
        self.name = f"{base} MDS" if return_mds else base

    def fit_transform(self, graphs: Sequence[nx.Graph]) -> Representation:
        import time
        from grakel import GraphKernel, graph_from_networkx

        t0 = time.perf_counter()
        grakel_graphs = []
        for g in graphs:
            gc = g.copy()
            nx.set_node_attributes(gc, 1, name="feature")
            grakel_graphs.append(next(graph_from_networkx([gc], as_Graph=True, node_labels_tag="feature")))

        if self.kernel_name in ("weisfeiler_lehman", "core_framework"):
            spec = [{"name": self.kernel_name}, {"name": "shortest_path"}]
        else:
            spec = [{"name": self.kernel_name}]

        gk = GraphKernel(kernel=spec, normalize=self.normalize)
        K = gk.fit_transform(grakel_graphs)
        D = -K + float(np.max(K))
        np.fill_diagonal(D, 0.0)
        D = np.maximum(D, 0.0)

        mds_2d = None
        if int(np.sum(np.var(D, axis=0) == 0)) < D.shape[1]:
            mds = MDS(
                n_components=2,
                dissimilarity="precomputed",
                random_state=self.mds_seed,
            )
            mds_2d = mds.fit_transform(D)

        elapsed = time.perf_counter() - t0
        if self.return_mds:
            return Representation(
                name=self.name,
                family=self.family,
                kind="vector",
                embeddings=mds_2d,
                distance_matrix=D,
                mds_2d=mds_2d,
                runtime_sec=elapsed,
                params={"kernel_name": self.kernel_name, "normalize": self.normalize, "return_mds": True},
            )
        return Representation(
            name=self.name,
            family=self.family,
            kind="distance",
            distance_matrix=D,
            mds_2d=mds_2d,
            runtime_sec=elapsed,
            params={"kernel_name": self.kernel_name, "normalize": self.normalize, "return_mds": False},
        )


# ---------------------------------------------------------------------------
# Baseline Family 2: NetLSD (Spectral Heat Trace)
# ---------------------------------------------------------------------------


class NetLSDEmbedder(BaseGraphEmbedder):
    """NetLSD spectral heat-trace graph embedding (Karate Club)."""

    family = "Embeddings"

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.name = "NetLSD"

    def fit_transform(self, graphs: Sequence[nx.Graph]) -> Representation:
        import time
        from karateclub import NetLSD

        t0 = time.perf_counter()
        model = NetLSD(**self.kwargs)
        model.fit([g.copy() for g in graphs])
        X = np.asarray(model.get_embedding(), dtype=float)
        pca_2d = PCA(n_components=2).fit_transform(X)
        return Representation(
            name=self.name,
            family=self.family,
            kind="vector",
            embeddings=X,
            mds_2d=pca_2d,
            runtime_sec=time.perf_counter() - t0,
            params=self.kwargs,
        )


# ---------------------------------------------------------------------------
# Baseline Family 3: FEATHER (Random-Walk Characteristic Functions)
# ---------------------------------------------------------------------------


class FEATHEREmbedder(BaseGraphEmbedder):
    """FEATHER-G random-walk characteristic function embedding (Karate Club)."""

    family = "Embeddings"

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.name = "FEATHER"

    def fit_transform(self, graphs: Sequence[nx.Graph]) -> Representation:
        import time
        from karateclub import FeatherGraph

        t0 = time.perf_counter()
        model = FeatherGraph(**self.kwargs)
        model.fit([g.copy() for g in graphs])
        X = np.asarray(model.get_embedding(), dtype=float)
        pca_2d = PCA(n_components=2).fit_transform(X)
        return Representation(
            name=self.name,
            family=self.family,
            kind="vector",
            embeddings=X,
            mds_2d=pca_2d,
            runtime_sec=time.perf_counter() - t0,
            params=self.kwargs,
        )


class Graph2VecEmbedder(BaseGraphEmbedder):
    """Graph2Vec WL-subtree document embedding (Karate Club, Table S.1)."""

    family = "Embeddings"

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.name = "Graph2Vec"

    def fit_transform(self, graphs: Sequence[nx.Graph]) -> Representation:
        import time
        from karateclub import Graph2Vec

        t0 = time.perf_counter()
        model = Graph2Vec(**self.kwargs)
        model.fit([g.copy() for g in graphs])
        X = np.asarray(model.get_embedding(), dtype=float)
        pca_2d = PCA(n_components=2).fit_transform(X)
        return Representation(
            name=self.name,
            family=self.family,
            kind="vector",
            embeddings=X,
            mds_2d=pca_2d,
            runtime_sec=time.perf_counter() - t0,
            params=self.kwargs,
        )


# ---------------------------------------------------------------------------
# Baseline Family 4: SpectralZoo (Random-Walk Spectral Moments)
# ---------------------------------------------------------------------------


def _est_spectral_moment(graph: nx.Graph, number_of_walks: int, number_of_steps: int) -> np.ndarray:
    """Random-walk return-probability spectral moment estimator (Jin & Zafarani, 2020)."""
    node_list = list(graph.nodes())
    moments = np.zeros(number_of_steps, dtype=float)
    for _ in range(number_of_walks):
        node = random.choice(node_list)
        w = node
        for step in range(number_of_steps):
            nbr_list = list(graph.neighbors(w))
            if not nbr_list:
                break
            w = random.choice(nbr_list)
            if w == node:
                moments[step] += 1.0
    return moments / float(number_of_walks)


class SpectralZooEmbedder(BaseGraphEmbedder):
    """SpectralZoo normalized Laplacian random-walk moment embeddings."""

    family = "Embeddings"

    def __init__(self, number_of_walks: int = 10000, number_of_steps: int = 4) -> None:
        self.number_of_walks = number_of_walks
        self.number_of_steps = number_of_steps
        self.name = "SpectralZoo"

    def fit_transform(self, graphs: Sequence[nx.Graph]) -> Representation:
        import time

        t0 = time.perf_counter()
        arr = np.vstack(
            [_est_spectral_moment(g, self.number_of_walks, self.number_of_steps) for g in graphs]
        )
        arr = arr[:, ~np.all(arr == 0, axis=0)]
        pca_2d = PCA(n_components=min(2, arr.shape[1])).fit_transform(arr)
        return Representation(
            name=self.name,
            family=self.family,
            kind="vector",
            embeddings=arr,
            mds_2d=pca_2d,
            runtime_sec=time.perf_counter() - t0,
            params={"number_of_walks": self.number_of_walks, "number_of_steps": self.number_of_steps},
        )


# ---------------------------------------------------------------------------
# Baseline Family 5: TopER (Topological Evolution Rate)
# ---------------------------------------------------------------------------


def _ensure_toper_patched() -> Any:
    """Import toper and apply runtime fix for toper==1.0.3 reduce_thresholds TypeError bug."""
    import toper

    tr = importlib.import_module("toper.threshold_reduction")
    tm = sys.modules.get("toper.main")

    def _fixed_reduce_thresholds(thresholds: List[float], max_len: int = 501) -> List[float]:
        return thresholds if len(thresholds) <= max_len else tr.reduce_list(thresholds, max_len)

    tr.reduce_thresholds = _fixed_reduce_thresholds
    if tm is not None:
        tm.reduce_thresholds = _fixed_reduce_thresholds
    return toper


class TopEREmbedder(BaseGraphEmbedder):
    """TopER sublevel filtration embeddings (Tola et al., 2024)."""

    family = "TopER"
    ALL_FILTRATIONS = ("degree", "popularity", "fricci", "oricci", "closeness")
    KEY_MAP = {"fricci": "forricci", "oricci": "olricci"}
    DISPLAY_MAP = {
        "degree": "TopER Degree",
        "popularity": "TopER Popularity",
        "fricci": "TopER Forricci",
        "oricci": "TopER Olricci",
        "closeness": "TopER Closeness",
        "all": "TopER All Filtrations",
    }

    def __init__(self, filtration: str = "degree", num_segm: int = 501) -> None:
        self.filtration = filtration
        self.num_segm = num_segm
        self.name = self.DISPLAY_MAP.get(filtration, f"TopER {filtration}")

    def fit_transform(self, graphs: Sequence[nx.Graph]) -> Representation:
        import time

        t0 = time.perf_counter()
        toper = _ensure_toper_patched()
        filts = self.ALL_FILTRATIONS if self.filtration == "all" else (self.filtration,)
        blocks = []
        for filt in filts:
            res = toper.main(list(graphs), [filt], num_segm=self.num_segm)
            key = self.KEY_MAP.get(filt, filt)
            blocks.append(np.asarray(res[f"{key}_sub"], dtype=float))
        X = np.concatenate(blocks, axis=1)
        pca_2d = PCA(n_components=min(2, X.shape[1])).fit_transform(X)
        return Representation(
            name=self.name,
            family=self.family,
            kind="vector",
            embeddings=X,
            mds_2d=pca_2d,
            runtime_sec=time.perf_counter() - t0,
            params={"filtration": self.filtration, "num_segm": self.num_segm},
        )


# ---------------------------------------------------------------------------
# Baseline Family 6: Persistent Homology (Persistence Images on Clique Complex)
# ---------------------------------------------------------------------------


def _ph_shortest_path_matrix(G: nx.Graph) -> np.ndarray:
    nodes = list(G.nodes())
    idx = {u: i for i, u in enumerate(nodes)}
    D = np.full((len(nodes), len(nodes)), np.inf, dtype=float)
    for u, lengths in nx.all_pairs_shortest_path_length(G):
        iu = idx[u]
        for v, dist in lengths.items():
            D[iu, idx[v]] = float(dist)
    return D


def _ph_ollivier_ricci(G: nx.Graph, alpha: float = 0.0) -> np.ndarray:
    import ot

    node_to_idx = {u: i for i, u in enumerate(G.nodes())}
    n = len(node_to_idx)
    measures = []
    for u in G.nodes():
        vals = np.zeros(n, dtype=float)
        vals[node_to_idx[u]] = alpha
        deg = G.degree(u)
        if deg > 0:
            for nbr in G.neighbors(u):
                vals[node_to_idx[nbr]] = (1.0 - alpha) / deg
        measures.append(vals)
    M = nx.floyd_warshall_numpy(G)
    curv = []
    for u, v in G.edges():
        dist = ot.emd2(measures[node_to_idx[u]], measures[node_to_idx[v]], M)
        curv.append(1.0 - dist)
    return np.asarray(curv, dtype=float)


def _ph_forman_ricci(G: nx.Graph) -> np.ndarray:
    curv = []
    for u, v in G.edges():
        du, dv = G.degree(u), G.degree(v)
        tri = len(set(G.neighbors(u)).intersection(G.neighbors(v)))
        curv.append(float(4 - du - dv + 3 * tri))
    return np.asarray(curv, dtype=float)


def _ph_extract_diagram(st: Any, k: int) -> np.ndarray:
    pairs = st.persistence(persistence_dim_max=True)
    diags = []
    for dim in range(k + 1):
        d_list = [(b, d, dim) for pdim, (b, d) in pairs if pdim == dim]
        if not d_list:
            d_list = [(0.0, 0.0, dim)]
        diags.append(d_list)
    return np.vstack(diags)


def _ph_pad_diagrams(diagrams: List[np.ndarray]) -> np.ndarray:
    D = np.vstack(diagrams)
    min_d, max_d = int(np.min(D[:, 2])), int(np.max(D[:, 2]))
    max_per_dim: Dict[int, int] = {}
    for diag in diagrams:
        for dim in range(min_d, max_d + 1):
            cnt = int(np.sum(diag[:, 2] == dim))
            max_per_dim[dim] = max(cnt, max_per_dim.get(dim, 2))
    padded = []
    for diag in diagrams:
        cur = diag
        for dim, target in max_per_dim.items():
            cnt = int(np.sum(cur[:, 2] == dim))
            if target > cnt:
                pad = np.zeros((target - cnt, 3), dtype=float)
                pad[:, 2] = dim
                cur = np.vstack((cur, pad))
        padded.append(cur)
    return np.stack(padded)


class PersistentHomologyEmbedder(BaseGraphEmbedder):
    """Persistent Homology + Persistence Image vectorization (Ballester & Rieck, 2024)."""

    family = "Persistent Homology"
    DISPLAY_MAP = {
        "vietoris_rips": "PH Vietoris Rips",
        "alpha_complex": "PH Alpha Complex",
        "laplacian": "PH Laplacian",
        "degree": "PH Degree",
        "forman_ricci_curvature": "PH Fricci",
        "ollivier_ricci_curvature": "PH Olricci",
    }

    def __init__(self, filtration: str = "vietoris_rips", k: int = 2, n_bins: int = 10) -> None:
        self.filtration = filtration
        self.k = k
        self.n_bins = n_bins
        self.name = self.DISPLAY_MAP.get(filtration, f"PH {filtration}")

    def fit_transform(self, graphs: Sequence[nx.Graph]) -> Representation:
        import time
        import gudhi as gd
        from gtda.diagrams import PersistenceImage
        from sklearn.manifold import spectral_embedding

        t0 = time.perf_counter()
        diagrams: List[np.ndarray] = []

        for g in graphs:
            if self.filtration == "vietoris_rips":
                D = _ph_shortest_path_matrix(g)
                st = gd.RipsComplex(distance_matrix=D).create_simplex_tree(max_dimension=self.k)
                diagrams.append(_ph_extract_diagram(st, self.k))
            elif self.filtration == "alpha_complex":
                adj = nx.adjacency_matrix(g).todense()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    emb = spectral_embedding(adj, n_components=3, eigen_solver="lobpcg")
                st = gd.AlphaComplex(points=emb).create_simplex_tree()
                diagrams.append(_ph_extract_diagram(st, self.k))
            else:
                gc = g.copy()
                if self.filtration == "degree":
                    vals = {v: float(deg) for v, deg in gc.degree()}
                    nx.set_node_attributes(gc, vals, "filtration")
                    e_vals = {e: max(vals[e[0]], vals[e[1]]) for e in gc.edges()}
                    nx.set_edge_attributes(gc, e_vals, "filtration")
                elif self.filtration == "laplacian":
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        spec = nx.laplacian_spectrum(gc)
                    vals = {v: float(c) for v, c in zip(gc.nodes(), spec)}
                    nx.set_node_attributes(gc, vals, "filtration")
                    e_vals = {e: max(vals[e[0]], vals[e[1]]) for e in gc.edges()}
                    nx.set_edge_attributes(gc, e_vals, "filtration")
                elif self.filtration in ("forman_ricci_curvature", "ollivier_ricci_curvature"):
                    curv = (
                        _ph_forman_ricci(gc)
                        if self.filtration == "forman_ricci_curvature"
                        else _ph_ollivier_ricci(gc)
                    )
                    e_vals = {e: float(c) for e, c in zip(gc.edges(), curv)}
                    nx.set_edge_attributes(gc, e_vals, "filtration")
                    nx.set_node_attributes(gc, -1.0, "filtration")
                else:
                    raise ValueError(f"Unknown PH filtration: {self.filtration}")

                st = gd.SimplexTree()
                for v, data in gc.nodes(data=True):
                    st.insert([v], filtration=data["filtration"])
                for u, v, data in gc.edges(data=True):
                    st.insert([u, v], filtration=data["filtration"])
                st.make_filtration_non_decreasing()
                st.expansion(self.k)
                diagrams.append(_ph_extract_diagram(st, self.k))

        all_d = _ph_pad_diagrams(diagrams)
        max_c = float(np.max(np.ma.masked_invalid(all_d)[:, :, 0]))
        max_d = float(np.max(np.ma.masked_invalid(all_d)[:, :, 1]))
        all_d[np.isinf(all_d)] = max(max_c, max_d)
        X = PersistenceImage(n_bins=self.n_bins).fit_transform(all_d)
        X = X.reshape(X.shape[0], -1)
        pca_2d = PCA(n_components=2).fit_transform(X)
        return Representation(
            name=self.name,
            family=self.family,
            kind="vector",
            embeddings=X,
            mds_2d=pca_2d,
            runtime_sec=time.perf_counter() - t0,
            params={"filtration": self.filtration, "k": self.k, "n_bins": self.n_bins},
        )


# ---------------------------------------------------------------------------
# Table S.2 Simple Structural Baselines (Sanity Checks)
# ---------------------------------------------------------------------------


class StructuralSummaryEmbedder(BaseGraphEmbedder):
    """Simple graph structural summaries (Appendix D.2.1, Table S.2)."""

    family = "Structural Summary"

    def __init__(self, feature: str = "summary") -> None:
        self.feature = feature
        self.name = f"Structural ({feature})"

    def fit_transform(self, graphs: Sequence[nx.Graph]) -> Representation:
        import time

        t0 = time.perf_counter()
        max_n = max(g.number_of_nodes() for g in graphs)
        rows = []
        for g in graphs:
            n = g.number_of_nodes()
            m = g.number_of_edges()
            comps = list(nx.connected_components(g))
            c = len(comps)
            clust = float(nx.average_clustering(g))
            diam = float(max(nx.diameter(g.subgraph(cp)) for cp in comps))
            asp = float(
                np.mean(
                    [
                        nx.average_shortest_path_length(g.subgraph(cp)) if len(cp) > 1 else 0.0
                        for cp in comps
                    ]
                )
            )
            degs = sorted([d for _, d in g.degree()], reverse=True)
            degs_pad = degs + [0] * (max_n - len(degs))
            L = nx.normalized_laplacian_matrix(g).toarray()
            eigs = np.linalg.eigvalsh(L)
            hist, _ = np.histogram(eigs, bins=10, range=(0.0, 2.0), density=False)

            if self.feature == "num_nodes":
                rows.append([float(n)])
            elif self.feature == "num_edges":
                rows.append([float(m)])
            elif self.feature == "clustering":
                rows.append([clust])
            elif self.feature == "avg_shortest_path":
                rows.append([asp])
            elif self.feature == "laplacian_hist":
                rows.append(hist.astype(float).tolist())
            elif self.feature == "degree_seq":
                rows.append([float(x) for x in degs_pad])
            elif self.feature == "summary":
                rows.append([float(n), float(m), float(c), clust, diam, asp])
            else:
                raise ValueError(f"Unknown structural feature {self.feature}")

        X = np.asarray(rows, dtype=float)
        pca_2d = PCA(n_components=min(2, X.shape[1])).fit_transform(X) if X.shape[1] >= 2 else None
        return Representation(
            name=self.name,
            family=self.family,
            kind="vector",
            embeddings=X,
            mds_2d=pca_2d,
            runtime_sec=time.perf_counter() - t0,
            params={"feature": self.feature},
        )


# ---------------------------------------------------------------------------
# Factory & Pre-configured Benchmark Suites
# ---------------------------------------------------------------------------


def build_embedder(key: str, **kwargs: Any) -> BaseGraphEmbedder:
    """Build any supported embedder by short string key."""
    table: Dict[str, Any] = {
        "diversity_curves": lambda: DiversityCurvesEmbedder(**kwargs),
        "diversity_curves_pca": lambda: DiversityCurvesEmbedder(apply_pca=True, **kwargs),
        "spread_function": lambda: SpreadFunctionEmbedder(**kwargs),
        "kernel_sp": lambda: KernelEmbedder("shortest_path", **kwargs),
        "kernel_wl_oa": lambda: KernelEmbedder("weisfeiler_lehman_optimal_assignment", **kwargs),
        "kernel_wl": lambda: KernelEmbedder("weisfeiler_lehman", **kwargs),
        "kernel_core": lambda: KernelEmbedder("core_framework", **kwargs),
        "kernel_pm": lambda: KernelEmbedder("pyramid_match", **kwargs),
        "kernel_nh": lambda: KernelEmbedder("neighborhood_hash", **kwargs),
        "netlsd": lambda: NetLSDEmbedder(**kwargs),
        "feather": lambda: FEATHEREmbedder(**kwargs),
        "graph2vec": lambda: Graph2VecEmbedder(**kwargs),
        "spectral_zoo": lambda: SpectralZooEmbedder(**kwargs),
        "toper_degree": lambda: TopEREmbedder("degree", **kwargs),
        "toper_all": lambda: TopEREmbedder("all", **kwargs),
        "ph_vr": lambda: PersistentHomologyEmbedder("vietoris_rips", **kwargs),
        "structural_summary": lambda: StructuralSummaryEmbedder("summary", **kwargs),
    }
    if key not in table:
        raise KeyError(f"Unknown embedder key {key!r}. Available: {sorted(table)}")
    return table[key]()


def default_table1_suite() -> List[BaseGraphEmbedder]:
    """The core Table 1 comparison suite (Diversity Curves + all 6 baseline families)."""
    return [
        DiversityCurvesEmbedder(),
        DiversityCurvesEmbedder(apply_pca=True),
        SpreadFunctionEmbedder(),
        KernelEmbedder("shortest_path"),
        KernelEmbedder("weisfeiler_lehman_optimal_assignment"),
        FEATHEREmbedder(),
        NetLSDEmbedder(),
        SpectralZooEmbedder(),
        PersistentHomologyEmbedder("vietoris_rips"),
        TopEREmbedder("degree"),
    ]


def full_table_s1_suite() -> List[BaseGraphEmbedder]:
    """All 31 methods from Appendix Table S.1 + Table S.2 structural sanity check."""
    suite: List[BaseGraphEmbedder] = [
        DiversityCurvesEmbedder(),
        DiversityCurvesEmbedder(apply_pca=True),
        SpreadFunctionEmbedder(),
        NetLSDEmbedder(),
        FEATHEREmbedder(),
        SpectralZooEmbedder(),
        Graph2VecEmbedder(),
    ]
    for kname in (
        "shortest_path",
        "weisfeiler_lehman_optimal_assignment",
        "core_framework",
        "weisfeiler_lehman",
        "pyramid_match",
        "neighborhood_hash",
    ):
        suite.append(KernelEmbedder(kname, return_mds=False))
        suite.append(KernelEmbedder(kname, return_mds=True))
    for tfilt in ("degree", "popularity", "fricci", "oricci", "closeness", "all"):
        suite.append(TopEREmbedder(tfilt))
    for pfilt in (
        "vietoris_rips",
        "laplacian",
        "alpha_complex",
        "forman_ricci_curvature",
        "degree",
        "ollivier_ricci_curvature",
    ):
        suite.append(PersistentHomologyEmbedder(pfilt))
    suite.append(StructuralSummaryEmbedder("summary"))
    suite.append(StructuralSummaryEmbedder("num_nodes"))
    return suite
