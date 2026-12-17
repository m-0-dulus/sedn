# SEDN integration smoke test

Executed successfully with `--bootstraps 10 --simulations 10 --cv-repeats 2 --cv-folds 3`.

- VIT complete common-variable cases: 420
- Multi-institution complete common-variable cases: 86
- VIT smoker-only complete cases: 394
- Paired scenarios: 9 per edge (gamma grid, with direction matched)
- Scenario edge rows: 270 total (135 per cohort)
- Paired differential rows: 135
- Differential edge summaries: 15
- Differential sign convention: Multi-institution minus VIT
- Zero boundary: `lower <= 0 <= upper` means zero is included; endpoints equal to zero are not sign-robust.
- Both Python files pass `py_compile`.

This is a software smoke test, not a publication-grade validation run. The small bootstrap and simulation counts are insufficient for final inference. Run the documented full settings before reporting results.

## Important estimator note
The current rank-Gaussian/copula + graphical-lasso estimator remains an exploratory approximation for mixed binary, ordinal and count data. The Pearson comparison is a v1-style proxy because the historical v1 source code was not present among the supplied files. To make an exact v1-versus-v2 claim, add the actual v1 implementation and rerun both methods on the same simulated datasets and splits.

