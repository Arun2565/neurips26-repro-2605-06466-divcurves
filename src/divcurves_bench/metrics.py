"""Evaluation metrics matching Table 1 / Table S.1 of arXiv:2605.06466, plus
leak-free grouped CV and a size-confounding diagnostic.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from sklearn.cluster import AgglomerativeClustering, k_means
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier

from .embedders import Representation


def _knn_cv_clean(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    precomputed: bool = False,
    k: int = 5,
    n_splits: int = 10,
    seed: int = 42,
) -> Dict[str, float]:
    """Leak-free 10-fold StratifiedGroupKFold kNN accuracy (disjoint node sizes across folds)."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    accs = []
    for idx_tr, idx_te in sgkf.split(np.arange(len(y)), y, groups=groups):
        assert len(set(idx_tr).intersection(set(idx_te))) == 0
        assert len(set(groups[idx_tr]).intersection(set(groups[idx_te]))) == 0
        if precomputed:
            X_tr = X[np.ix_(idx_tr, idx_tr)]
            X_te = X[np.ix_(idx_te, idx_tr)]
            clf = KNeighborsClassifier(n_neighbors=min(k, len(idx_tr)), metric="precomputed")
        else:
            X_tr, X_te = X[idx_tr], X[idx_te]
            clf = KNeighborsClassifier(n_neighbors=min(k, len(idx_tr)))
        clf.fit(X_tr, y[idx_tr])
        accs.append(float(accuracy_score(y[idx_te], clf.predict(X_te))))
    return {"mean": float(np.mean(accs)), "std": float(np.std(accs))}


def _knn_cv_upstream_exact(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    precomputed: bool = False,
    k: int = 5,
    n_splits: int = 10,
    seed: int = 42,
) -> Dict[str, float]:
    """Exact replica of upstream `diversity_curves.classifiers.knn_classifier` for parity auditing.

    Note: Upstream `make_splits` uses `GroupShuffleSplit.split(train_ok_split, ...)`
    and stores positional indices `train_i_split` without indexing `train_ok_split[train_i_split]`,
    causing train/test overlap on 15-21 of 24 test samples per fold. We preserve this mode
    strictly for exact verification of published Table 1 / Table S.1 accuracy numbers.
    """
    np.random.seed(seed)
    outer = StratifiedGroupKFold(n_splits=n_splits, shuffle=True)
    all_idxs = np.arange(len(y))
    accs = []
    for train_ok, test_ok in outer.split(X=all_idxs, y=y, groups=groups):
        inner = GroupShuffleSplit(n_splits=1, test_size=0.1)
        train_i, _ = next(inner.split(train_ok, y[train_ok], groups=groups[train_ok]))
        idx_tr = train_i  # exact upstream behavior
        idx_te = all_idxs[test_ok]
        if precomputed:
            X_tr = X[np.ix_(idx_tr, idx_tr)]
            X_te = X[np.ix_(idx_te, idx_tr)]
            clf = KNeighborsClassifier(n_neighbors=min(k, len(idx_tr)), metric="precomputed")
        else:
            X_tr, X_te = X[idx_tr], X[idx_te]
            clf = KNeighborsClassifier(n_neighbors=min(k, len(idx_tr)))
        clf.fit(X_tr, y[idx_tr])
        accs.append(float(accuracy_score(y[idx_te], clf.predict(X_te))))
    return {"mean": float(np.mean(accs)), "std": float(np.std(accs))}


def compute_size_confounding_score(
    rep: Representation, n_nodes: Sequence[int]
) -> Dict[str, float]:
    """Quantify size-sensitivity: Spearman correlation between pairwise representation distance
    and pairwise node-count difference |n_i - n_j| (lower = more size-invariant).
    """
    n_arr = np.asarray(n_nodes, dtype=float)
    n_diff = pdist(n_arr[:, None], metric="cityblock")
    if rep.kind == "distance":
        D = rep.distance_matrix
        assert D is not None
        iu = np.triu_indices(D.shape[0], k=1)
        d_vec = D[iu]
    else:
        assert rep.embeddings is not None
        d_vec = pdist(rep.embeddings, metric="euclidean")
    rho, pval = spearmanr(d_vec, n_diff)
    return {
        "size_distance_spearman_rho": float(rho) if np.isfinite(rho) else 0.0,
        "size_distance_spearman_p": float(pval) if np.isfinite(pval) else 1.0,
    }


def evaluate_representation(
    rep: Representation,
    labels: Sequence[int],
    n_nodes: Sequence[int],
    n_resamples: int = 100,
    resample_frac: float = 0.5,
    include_upstream_cv: bool = True,
) -> Dict[str, Any]:
    """Evaluate a Representation using all Table 1 / Table S.1 metrics."""
    y = np.asarray(labels, dtype=int)
    groups = np.asarray(n_nodes, dtype=int)
    N = len(y)
    sample_size = int(N * resample_frac)

    silh_vals, db_vals, ch_vals, ari_km_vals, ari_ag_vals = [], [], [], [], []
    is_dist = rep.kind == "distance"

    for i in range(n_resamples):
        np.random.seed(i)
        idx = np.random.choice(N, size=sample_size, replace=False)
        y_s = y[idx]
        n_clusters = len(np.unique(y_s))

        if is_dist:
            assert rep.distance_matrix is not None
            D_s = rep.distance_matrix[np.ix_(idx, idx)]
            silh_vals.append(float(silhouette_score(D_s, y_s, metric="precomputed")))
            agg = AgglomerativeClustering(
                n_clusters=n_clusters, metric="precomputed", linkage="average"
            ).fit(D_s)
            ari_ag_vals.append(float(adjusted_rand_score(y_s, agg.labels_)))
        else:
            assert rep.embeddings is not None
            X_s = rep.embeddings[idx]
            silh_vals.append(float(silhouette_score(X_s, y_s, metric="euclidean")))
            db_vals.append(float(davies_bouldin_score(X_s, y_s)))
            ch_vals.append(float(calinski_harabasz_score(X_s, y_s)))
            _, km_labels, _ = k_means(
                X_s, n_clusters=n_clusters, init="k-means++", n_init="auto"
            )
            ari_km_vals.append(float(adjusted_rand_score(y_s, km_labels)))
            agg = AgglomerativeClustering(
                n_clusters=n_clusters, metric="euclidean", linkage="average"
            ).fit(X_s)
            ari_ag_vals.append(float(adjusted_rand_score(y_s, agg.labels_)))

    X_eval = rep.distance_matrix if is_dist else rep.embeddings
    assert X_eval is not None
    cv_clean = _knn_cv_clean(X_eval, y, groups, precomputed=is_dist)
    cv_up = _knn_cv_upstream_exact(X_eval, y, groups, precomputed=is_dist) if include_upstream_cv else None
    size_diag = compute_size_confounding_score(rep, groups)

    out: Dict[str, Any] = {
        "method": rep.name,
        "family": rep.family,
        "kind": rep.kind,
        "embedding_dim": int(rep.embeddings.shape[1]) if rep.embeddings is not None else int(X_eval.shape[0]),
        "runtime_sec": float(rep.runtime_sec),
        "silh_mean": float(np.mean(silh_vals)),
        "silh_std": float(np.std(silh_vals)),
        "db_mean": float(np.mean(db_vals)) if db_vals else None,
        "db_std": float(np.std(db_vals)) if db_vals else None,
        "ch_mean": float(np.mean(ch_vals)) if ch_vals else None,
        "ch_std": float(np.std(ch_vals)) if ch_vals else None,
        "ari_kmeans_mean": float(np.mean(ari_km_vals)) if ari_km_vals else None,
        "ari_kmeans_std": float(np.std(ari_km_vals)) if ari_km_vals else None,
        "ari_agglo_mean": float(np.mean(ari_ag_vals)),
        "ari_agglo_std": float(np.std(ari_ag_vals)),
        "acc_clean_mean": cv_clean["mean"],
        "acc_clean_std": cv_clean["std"],
        "acc_upstream_mean": cv_up["mean"] if cv_up else None,
        "acc_upstream_std": cv_up["std"] if cv_up else None,
        **size_diag,
    }
    return out
