# Final checks

Written by tools/final_checks.py on the hand-in commit that carries this file. Do not edit it.

Result: no problem found: 21 check(s) passed, 2 not checked (what the gate passed; the command reproduces the numbers), 4 file(s) not inspected, 0 cleared by a FORMAT: line, 0 open check(s) disclosed.

This is not a privacy guarantee: read the cleaned trace and the file list before you make the Space public.

Compute: the hand-in holds no jobs.tsv, so it shows no job started through the launcher. Any GPU job run for this project otherwise, or recorded only outside the hand-in, is NOT CHECKED here: its cost, approvals and outputs.
Spending policy: no launch recorded (no jobs.tsv in the hand-in).
Gate (results/gate.json): passed on 20 run(s) of arm(s) Diversity Curves (SP, PCA-2), Diversity Curves (Shortest Path), FEATHER, Kernel Core Framework, Kernel Shortest Path, Kernel WL Optimal Assignment, NetLSD, PH Vietoris Rips, SpectralZoo, Spread Function (Shortest Path), TopER Degree.
Units with more than one record: 0 (all counted).

## Recorded on your user's behalf: read it, and confirm with your user that they said this

Nothing: no approval, launch without a passed gate, waiver or policy edit in jobs.tsv.

Not checked:
- that the results point the way the claim says: the gate passed (the results are not empty), and its own lines say that arms are NOT BETTER THAN THE TRIVIAL REFERENCE
- that the arms beat a meaningful fixed answer: the trivial reference was declared to score zero (--trivial-is-zero: Silhouette score of 0.0 is the analytical reference for overlapping clusters (Structural num_nodes control scores -0.083))
- that `bash run.sh` reproduces results/summary.json: a dry run stops before training and evaluation. To check the scoring step in a fresh clone: submission-details.md, "Before you say it is done"

Files not inspected (no scan could read them; look at each yourself before the Space is public):
- figures/fig1_silhouette_comparison.png: binary
- figures/fig2_pca_vs_baselines.png: binary
- figures/fig3_diversity_curves_by_model.png: binary
- figures/fig4_multiseed_and_ablations.png: binary
