# SEDN v2 smoke-test report

- VIT complete common-variable rows: 420 / 420
- Multi-institution complete common-variable rows: 86 / 101
- Estimator: empirical Gaussian-copula rank-score approximation + graphical lasso
- VIT smoking status: user-confirmed 1=smoker, 0=non-smoker
- Multi-institution smoking status: explicit Yes=1, No=0
- Bootstrap replicates: 10 (smoke test only)
- Synthetic experiments: 10 (smoke test only)
- Surrogate test R²: -0.1064 (not interpretable with only 3 test simulations)

**Do not use this smoke-test run for manuscript results.** Run `python3 sedn_v2.py --bootstraps 200 --simulations 200` for the full computational run. VIT coding was confirmed by the user; signed paired-scenario differential envelopes are now generated. The small smoke-test run is still not suitable for manuscript claims.
