# Organizer Claim Card — arXiv:2605.06466

- **Paper:** Katharina Limbeck, Nadja Häusermann, Martin Carrasco, Guy Wolf, Bastian Rieck — *Diversity Curves for Graph Representation Learning* (NeurIPS 2026, poster, main track).
- **arXiv:** https://arxiv.org/abs/2605.06466 (v2, 10 Nov 2026)
- **OpenReview:** https://openreview.net/forum?id=CrzgnsQq7F
- **Official Code:** https://github.com/aidos-lab/diversity_curves (pinned commit `dae5d89f6c51b70f2b02ad465e4d5167c886cd15`, `magnipy@006af508f706a1bb1fdbb74c67ce691ea0772f03`)
- **Claim source:** Table 1, page 7 (full version with more baselines in Table S.1, page 30)
- **Difficulty:** standard

## Assigned Claim

> On 240 synthetic graphs (10–29 nodes) from four random-graph models (ER, RP, SBM, RG), shortest-path diversity curves reach a silhouette score of **0.42 ± 0.03** for the true model labels, compared with **0.28 ± 0.04** for the best baseline (shortest-path graph kernel) and **0.11 or less** for NetLSD, FEATHER, SpectralZoo, TopER, PH Vietoris-Rips and the WL optimal-assignment kernel.

## Metric & Comparison

- **Primary metric:** Silhouette score (higher is better) of the $L^2$ / kernel-derived distances (`-K + max K`) with the true generating-model labels; `±` is the standard deviation over 100 random resamples of 50% of the graphs (one generated dataset, not seeds).
- **Secondary metrics (Table 1 / Table S.1):** 10-fold stratified grouped CV kNN accuracy ($k=5$, grouped by node cardinality), Davies-Bouldin ($\downarrow$), Calinski-Harabasz ($\uparrow$), ARI k-means ($\uparrow$), ARI agglomerative ($\uparrow$).
- **Comparison:** Diversity curves vs. Kernel WL Optimal Assignment, Kernel Shortest Path, TopER, NetLSD, FEATHER, SpectralZoo, PH Vietoris-Rips (plus full Table S.1 baselines: Spread Function, Graph2Vec, Kernel Core Framework/WL/Pyramid Match/Neighbourhood Hash + MDS, all TopER sublevel filtrations, all 6 PH filtrations, and Table S.2 simple structural summaries) on the exact same 240 graphs.

## Falsification Criterion

> On a regenerated dataset with the stated parameters, the diversity-curve silhouette score is not above the best baseline's (in particular the shortest-path kernel's) by more than the resample std, or it falls below 0.35.

## Data Specification (Appendix D.2.1)

For each cardinality $n \in \{10, \dots, 29\}$, generate 3 graphs from each of 4 random-graph models ($4 \times 20 \times 3 = 240$ graphs):
1. **ER:** Erdős-Rényi $G_{n,p}$ with $p = 0.75$.
2. **RP (`RPG`):** Random partition graph, 3 equal communities ($\lfloor n/3 \rfloor, \lfloor n/3 \rfloor, n - 2\lfloor n/3 \rfloor$), $p_{\text{in}} = 0.9$, $p_{\text{out}} = 0.1$.
3. **SBM:** Stochastic block model, 4 equal communities ($\lfloor n/4 \rfloor$ repeated 3 times + remainder), $p_{\text{in}} = 0.8$, $p_{\text{out}} = 0.05$.
4. **RG:** Random geometric graph in the unit square $[0,1]^2$ with radius $r = 0.25$.
