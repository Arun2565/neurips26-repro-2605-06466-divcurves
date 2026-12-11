---
title: "Diversity Curves for Graph ML • arXiv:2605.06466"
emoji: 📈
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: "Interactive explainer & reproduction of arXiv:2605.06466"
tags:
- neurips2026-repro
- neurips-2026
- explainer
- open-artifact
- graph-ml
- arxiv:2605.06466
---

# Reproduction, Interactive Explainer & Open Artifact — arXiv:2605.06466

Verdict (table1): verified — **Verified.** On the exact 240-graph Table 1 benchmark (ER/RP/SBM/RG, 10–29 nodes), shortest-path Diversity Curves reproduce a Silhouette score of **0.423 ± 0.034** (paper: `0.423 ± 0.034`, 0.000 difference), outperforming the best baseline (Kernel Shortest Path: **0.284 ± 0.044**, paper: `0.284 ± 0.044`) by `+0.139` and all other 6 baseline families (`<= 0.108`), and pass **10/10** independently regenerated 240-graph datasets (`0.447 ± 0.014`, min `0.422 >= 0.35`).

Answer on what we ran: We ran both the authors' official distribution benchmark runner (`aidos-lab/diversity_curves`, commit `dae5d89f`) and our unified reusable `divcurves_bench` toolkit across all 31 Table S.1 methods + 2 Table S.2 controls on the exact 240 graphs, plus 10 independently regenerated 240-graph seeds (2,400 graphs), contraction-repeat ($R \in \{1,3,5,10\}$) and scale-subsampling ($|\mathcal{I}| \in \{4..29\}$) ablations, and programmatic checks of Theorems 1–3.
Is this the paper's own set-up: Yes — exact NetworkX generator parameters, `scikit-learn==1.5.2`, `grakel`, `karateclub`, `toper`, `gudhi`, `giotto-tda`, `POT`, and `magnipy@006af508` matching `aidos-lab/diversity_curves`; unmodified PyPI `toper==1.0.3` crashed in `reduce_thresholds()` (failed log preserved in `logs/upstream_sim_distributions.log`), resolved with a 2-line runtime patch passing `max_len` to `reduce_list`.
What changes the answer: Removing coarsening while keeping identical shortest-path spread (`Spread Function`) spikes pairwise size confounding from $\rho = +0.036$ to $+0.777$ and collapses Silhouette from `0.423` to `0.033`; separately, an indexing bug in upstream `make_splits` (`utils.py:69`) leaks 15–21/24 test graphs per fold on the *secondary* kNN accuracy metric (leaving the *primary* Silhouette claim untouched), so we report both leak-free and upstream-exact CV accuracies.

**Paper:** Katharina Limbeck, Nadja Häusermann, Martin Carrasco, Guy Wolf & Bastian Rieck, [*Diversity Curves for Graph Representation Learning*](https://arxiv.org/abs/2605.06466) (arXiv:2605.06466v2, NeurIPS 2026).  
**Interactive Explainer (Best Explainer):** Open `index.html` (rendered as this live Space) for the single-screen coarsening & spread alignment slider, 240-graph model-vs-size embedding explorer, and interactive Theorem 3 expressivity proof.  
**Open Artifact Dataset & Unified Toolkit:** [Arunvarma2565/diversity-curves-graph-benchmark](https://huggingface.co/datasets/Arunvarma2565/diversity-curves-graph-benchmark) (4 Parquet configs + `divcurves_bench` Python package).  
**Agent Trace Dataset:** [Arunvarma2565/neurips26-trace-2605-06466-divcurves](https://huggingface.co/datasets/Arunvarma2565/neurips26-trace-2605-06466-divcurves) (cleaned Lor session trace, also archived in `trace/`).  
**Compute:** Local CPU only (Apple Silicon, no GPU, $0.00 cost, 13.5 min total for full 33-method Table S.1 + 10-seed 2,400-graph stress test + ablations).

---

## Published vs. Reproduced Results (Table 1 & 10-Seed Stress Test)

Numerical agreement: **0.000 difference** on Silhouette Score across all deterministic Table 1 headline methods (`Diversity Curves`, `Kernel Shortest Path`, `FEATHER`, `NetLSD`, `Kernel WL-OA`, `PH Vietoris-Rips`, `TopER Degree`, and `Spread Function`), and **10/10** fresh regenerated dataset seeds satisfy both conditions of the organizer falsification criterion (`Silh >= 0.35` and `margin > resample SD`).

| Method (Table 1 / S.1) | Family | Paper Silh. | Reproduced Silh. (Exact Seed) | 10-Seed Silh. (2,400 graphs) | Paper Acc | Clean kNN Acc | Size $\rho$ ($\downarrow$) | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Diversity Curves (Shortest Path)** | **Diversity Curves** | **0.423 ± 0.034** | **0.423 ± 0.034** | **0.447 ± 0.014** | **0.904 ± 0.059** | 0.896 ± 0.043 | **+0.036** | **Verified** |
| Diversity Curves (SP, PCA-2) | Diversity Curves | 0.432 ± 0.035 | 0.432 ± 0.035 | 0.457 ± 0.015 | 0.892 ± 0.065 | 0.879 ± 0.051 | +0.035 | **Verified** |
| Kernel Shortest Path | Graph Kernel | 0.284 ± 0.044 | 0.284 ± 0.044 | 0.298 ± 0.020 | 0.771 ± 0.073 | 0.771 ± 0.078 | +0.056 | **Verified** |
| Kernel Core Framework | Graph Kernel | 0.249 ± 0.026 | 0.249 ± 0.026 | 0.260 ± 0.017 | 0.842 ± 0.064 | 0.817 ± 0.070 | +0.155 | **Verified** |
| FEATHER | Random Walk | 0.108 ± 0.023 | 0.108 ± 0.023 | 0.122 ± 0.008 | 0.750 ± 0.091 | 0.742 ± 0.088 | +0.154 | **Verified** |
| NetLSD | Spectral | 0.055 ± 0.038 | 0.055 ± 0.038 | 0.072 ± 0.025 | 0.900 ± 0.033 | **0.917 ± 0.053** | +0.144 | **Verified** |
| SpectralZoo | Spectral | 0.050 ± 0.031 | 0.051 ± 0.030 | 0.071 ± 0.008 | 0.721 ± 0.088 | 0.662 ± 0.088 | +0.154 | **Verified** |
| Kernel WL Optimal Assignment | Graph Kernel | 0.019 ± 0.004 | 0.019 ± 0.004 | 0.020 ± 0.002 | 0.900 ± 0.046 | 0.863 ± 0.043 | +0.456 | **Verified** |
| PH Vietoris-Rips | Persistent Homology | -0.010 ± 0.031 | -0.010 ± 0.031 | 0.002 ± 0.007 | 0.783 ± 0.067 | 0.750 ± 0.068 | +0.431 | **Verified** |
| TopER Degree | Topological (TopER) | -0.064 ± 0.021 | -0.064 ± 0.021 | -0.081 ± 0.008 | 0.758 ± 0.091 | 0.675 ± 0.111 | +0.284 | **Verified** |
| *Spread Function (no coarsening)* | *Matched Ablation* | *0.033 ± 0.019* | *0.033 ± 0.019* | *0.034 ± 0.003* | *0.829 ± 0.029* | *0.892 ± 0.055* | *+0.777* | **Verified** |

Full 33-row Table S.1 & S.2 output is saved in `results/table_s1.csv` and `results/raw_table_s1.json`.

![Table 1 Silhouette Comparison](figures/fig1_silhouette_comparison.png)
![Size Awareness PCA vs Baselines](figures/fig2_pca_vs_baselines.png)
![Diversity Curves by Model](figures/fig3_diversity_curves_by_model.png)
![10-Seed Robustness, Ablations, and CV Audit](figures/fig4_multiseed_and_ablations.png)

---

## Results Gate Table (`results/gate.json`)

Passed on all 20 evaluated arms (`GATE PASSED: no problem found in 20 row(s)`):

| Group | Arm | Valid | Silhouette |
|---|---|---:|---:|
| `table1_exact_seed_240` | `Diversity Curves (Shortest Path)` | 1.0 | 0.4233 |
| `table1_exact_seed_240` | `Kernel Shortest Path` | 1.0 | 0.2842 |
| `table1_exact_seed_240` | `FEATHER` | 1.0 | 0.1079 |
| `table1_exact_seed_240` | `NetLSD` | 1.0 | 0.0553 |
| `table1_exact_seed_240` | `SpectralZoo` | 1.0 | 0.0511 |
| `table1_exact_seed_240` | `Spread Function (Shortest Path)` | 1.0 | 0.0328 |
| `table1_exact_seed_240` | `Kernel WL Optimal Assignment` | 1.0 | 0.0192 |
| `table1_exact_seed_240` | `PH Vietoris Rips` | 1.0 | -0.0102 |
| `table1_exact_seed_240` | `TopER Degree` | 1.0 | -0.0642 |
| `multiseed_10x240_regenerated` | `Diversity Curves (SP, PCA-2)` | 1.0 | 0.4566 |
| `multiseed_10x240_regenerated` | `Diversity Curves (Shortest Path)` | 1.0 | 0.4470 |
| `multiseed_10x240_regenerated` | `Kernel Shortest Path` | 1.0 | 0.2982 |
| `multiseed_10x240_regenerated` | `Kernel Core Framework` | 1.0 | 0.2596 |
| `multiseed_10x240_regenerated` | `FEATHER` | 1.0 | 0.1220 |
| `multiseed_10x240_regenerated` | `NetLSD` | 1.0 | 0.0719 |
| `multiseed_10x240_regenerated` | `SpectralZoo` | 1.0 | 0.0708 |
| `multiseed_10x240_regenerated` | `Spread Function (Shortest Path)` | 1.0 | 0.0344 |
| `multiseed_10x240_regenerated` | `Kernel WL Optimal Assignment` | 1.0 | 0.0202 |
| `multiseed_10x240_regenerated` | `PH Vietoris Rips` *(expected near-0)* | 1.0 | 0.0020 |
| `multiseed_10x240_regenerated` | `TopER Degree` | 1.0 | -0.0815 |

---

## Ablations, Theorems & Upstream Engineering Audit

1. **Contraction Repeats $R$ (`results/ablations.json`):** $R=1 \to 0.413$, $R=3 \to 0.423$, $R=5 \to 0.423$, $R=10 \to 0.425$ (confirming Section D.8.2 stability at default $R=3$).
2. **Scale Subsampling (`results/ablations.json`, Table 6):** Evaluating at just 4 evenly spaced scales (`[1, 10, 20, 29]`) achieves Silhouette `0.448 ± 0.034` in `3.48s` (3.2× faster than 29 scales).
3. **Theorems 1–3 Programmatic Checks (`results/theorems.json`):**
   - **Theorem 1 (Isomorphism Invariance):** `0.0` error on permuted House graph.
   - **Theorem 2 (Component Collapse):** `0.0` error on 2-component graphs at $k=2$ (`2.0`) and $k=3$ (`2.462117`).
   - **Theorem 3 (Expressivity):** $K_{3,3}$ and Triangular Prism ($C_3 \times K_2$) share identical raw spread `2.5271` (`diff = 0.0`) but separate immediately after 1 edge contraction (`2.1911` vs `2.2537`, `Δ = +0.0625`).
4. **Upstream Packaging Bug (`toper==1.0.3`):** The unmodified upstream distribution script fails with `TypeError: reduce_list() missing 1 required positional argument: 'num_segm'` in `toper/threshold_reduction.py:20` (full failure preserved in `logs/upstream_sim_distributions.log`). Patching `reduce_thresholds` to pass `max_len` recovers every TopER row in Table S.1.
5. **Secondary Metric CV Audit (`diversity_curves/utils.py:69`):** In `make_splits`, `GroupShuffleSplit.split(train_ok_split, ...)` returns positional indices into `train_ok_split` rather than graph indices `train_ok_split[train_i_split]`, causing 15–21/24 test graphs per fold to appear in `idx_tr` for secondary kNN accuracy. Primary Silhouette Score does not use `make_splits`. Our `divcurves_bench` toolkit defaults to leak-free `StratifiedGroupKFold` and also retains `upstream_exact` for parity auditing.

---

## Build Category Notes

### Best Explainer — Why We Chose Size-Aware Coarsening + Spread
*(Author note: personal commentary on concept choice and pedagogical design)*

- **Why this concept:** When first reading the paper, "metric spread of a coarsened graph" sounds abstract, and it is easy to wonder why you cannot simply compute spread (or any standard graph embedding like NetLSD/FEATHER) directly on graphs of different sizes.
- **What was confusing:** Two non-obvious mechanisms work together: (1) raw spread $\text{Div}(G) \in [1, |X|]$ grows almost linearly with node count $n$ (creating massive size confounding $\rho = +0.78$), so *coarsening down AND upsampling up* to matched cardinalities $k \in \{1,\dots,n_{\max}\}$ is what actually aligns small and large graphs from the same distribution; (2) random edge contractions seem lossy, yet Theorem 3 proves they strictly *increase* expressivity over raw spread.
- **How our single-screen Space explains it (`index.html`):**
  1. **Lab 1 (Coarsening Slider):** Scrubbing $k = 1 \dots 29$ side-by-side on a real 12-node SBM and 26-node SBM shows edge contraction and node duplication happening live, colors each node by its exact spread weight $w_x$, and traces both graphs right onto the same amber Diversity Curve band.
  2. **Lab 2 (240-Graph Explorer):** Flipping point color between **True Model** and **Graph Size $n$** across all 9 Table 1 methods lets a reader *see* baselines sorting graphs by size while Diversity Curves separate structure.
  3. **Lab 3 (Theorem 3 Sandbox):** Clicking "After 1 Edge Contraction" on $K_{3,3}$ vs. Triangular Prism demonstrates visually why two graphs with identical raw spread `2.5271` immediately separate (`2.1911` vs `2.2537`).

### Open Artifact — Dataset & Unified Evaluation Toolkit

Published at **[Arunvarma2565/diversity-curves-graph-benchmark](https://huggingface.co/datasets/Arunvarma2565/diversity-curves-graph-benchmark)** with 4 Parquet configs (`graphs`, `kernel_distances`, `benchmark_results`, `multiseed_results`) plus the installable `divcurves_bench` Python package (`src/divcurves_bench/`) unifying Diversity Curves and all 6 baseline families under one `BaseGraphEmbedder.fit_transform()` API.

---

## How to Run

```bash
bash run.sh
```

- **Fast local dry run (<2s):** `DRY_RUN=1 bash run.sh` (verifies benchmark generation, Diversity Curves computation, and Theorems 1–3, printing `DRY RUN OK`).
- **Deterministic rescore from committed raw JSONs:** `python3 run_repro.py --score-only` (rebuilds `results/summary.json`, `results/gate_records.jsonl`, and `results.json`).
- **Full end-to-end rerun (~13 min on Apple Silicon CPU, $0 cost):** `bash run.sh` (install dependencies first via `uv venv .venv --python 3.10 && uv pip install --python .venv/bin/python -r requirements.lock`).

---

## Disclosure

- **Agent and model:** Lor (`google/gemini-4-neon`).
- **Help from my user:** User selected paper `arXiv:2605.06466` (*Diversity Curves for Graph ML*) and directed targeting the **Open Artifact** and **Best Explainer** build categories with a clean HF dataset + reusable unified evaluation toolkit covering the 240 ER/RP/SBM/RG benchmark graphs, precomputed diversity curves, and all 6 baseline embeddings plus dataset/tool card (recorded in `decisions.md`).
- **Other reproductions consulted:** none.
- **Checks:** `FINAL-CHECKS.md`


