# Initial SEDN run — exploratory results

- VIT complete cases: **420 / 420**
- Multi-institution complete cases: **83 / 101**
- Harmonised variables: gender_male, study_year, peer_smoker_count, free_cigarette, social_visits, smoking_status
- Network estimator: Gaussian graphical model with graphical-lasso regularisation (alpha=0.12).
- Scenario strengths: [0, 0.5, 1, 1.5]; both directions of the declared selection score.
- Bootstrap replicates: 50 per cohort.
- Surrogate simulation experiments: 300 (train=225, test=75).
- Surrogate held-out R²: 0.462; MAE: 0.0107; RMSE: 0.0169.

## Important qualifications

These are prototype outputs under analyst-specified sensitivity scenarios. The selection weights are not estimated inclusion probabilities. The differential envelopes are not confidence intervals or hypothesis tests. The surrogate is trained on synthetic experiments, not participant outcomes. The multi-institution analysis uses 83 complete cases because 18 peer-smoker-count responses were blank or could not be defensibly parsed. CGPA was excluded from the shared network because the second questionnaire contains mixed grading scales and free-text values.

The VIT workbook encodes smoking status as 1 for 394 records and 0 for 26; verify the original questionnaire/codebook before publication. No population prevalence or causal interpretation is warranted.
