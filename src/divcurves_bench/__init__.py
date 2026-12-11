"""divcurves_bench: Unified benchmark & evaluation toolkit for arXiv:2605.06466."""

from .benchmark import (
    DEFAULT_MODEL_PARAMS,
    MODEL_DISPLAY_NAMES,
    GraphBenchmark,
    generate_benchmark,
    graph_to_edge_lists,
    edge_lists_to_graph,
    load_hf_benchmark,
)
from .coarsening import (
    compute_spread,
    compute_spread_weights,
    compute_diversity_curve,
    trace_coarsening_trajectory,
    shortest_path_distance_matrix,
)
from .embedders import (
    Representation,
    BaseGraphEmbedder,
    DiversityCurvesEmbedder,
    SpreadFunctionEmbedder,
    KernelEmbedder,
    NetLSDEmbedder,
    FEATHEREmbedder,
    SpectralZooEmbedder,
    TopEREmbedder,
    PersistentHomologyEmbedder,
    Graph2VecEmbedder,
    StructuralSummaryEmbedder,
    build_embedder,
    default_table1_suite,
    full_table_s1_suite,
)
from .metrics import (
    evaluate_representation,
    compute_size_confounding_score,
)
from .theory import (
    verify_theorem1_isomorphism,
    verify_theorem2_components,
    verify_theorem3_expressivity,
)

__all__ = [
    "DEFAULT_MODEL_PARAMS",
    "MODEL_DISPLAY_NAMES",
    "GraphBenchmark",
    "generate_benchmark",
    "graph_to_edge_lists",
    "edge_lists_to_graph",
    "load_hf_benchmark",
    "compute_spread",
    "compute_spread_weights",
    "compute_diversity_curve",
    "trace_coarsening_trajectory",
    "shortest_path_distance_matrix",
    "Representation",
    "BaseGraphEmbedder",
    "DiversityCurvesEmbedder",
    "SpreadFunctionEmbedder",
    "KernelEmbedder",
    "NetLSDEmbedder",
    "FEATHEREmbedder",
    "SpectralZooEmbedder",
    "TopEREmbedder",
    "PersistentHomologyEmbedder",
    "Graph2VecEmbedder",
    "StructuralSummaryEmbedder",
    "build_embedder",
    "default_table1_suite",
    "full_table_s1_suite",
    "evaluate_representation",
    "compute_size_confounding_score",
    "verify_theorem1_isomorphism",
    "verify_theorem2_components",
    "verify_theorem3_expressivity",
]
