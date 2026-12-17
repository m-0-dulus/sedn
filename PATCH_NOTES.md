# Implementation notes

- Rebuilt sensitivity summaries from `scenario_edge_weights_v2.csv`; app chart and table filter the same rows.
- Differential envelopes are built by a validated one-to-one merge on scenario ID, gamma, direction and edge.
- Sign convention is explicitly `Multi-institution minus VIT`.
- Zero handling uses `lower <= 0 <= upper`; an interval touching zero is not sign-robust.
- Bootstrap percentile intervals and bootstrap selection frequency are reported separately from selection-scenario envelopes.
- Added repeated K-fold benchmark on matched simulated data: Pearson v1-style proxy versus rank-Gaussian copula v2.
- Integrated the VIT smoker-only exploratory subnetwork.
- Estimator remains exploratory; no unsupported MGM claim is made.

