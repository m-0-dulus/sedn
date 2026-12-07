# SEDN Explorer — research prototype

This project contains an exploratory computational implementation of Selection-Envelope Differential Networks (SEDN) using the two questionnaire files available in the conversation.

## Included

- `sedn_pipeline.py`: data harmonisation, cohort-specific regularised partial-correlation networks, hypothetical selection-scenario weighting, edge sensitivity envelopes, bootstrap edge stability, simulation experiments and a random-forest surrogate.
- `app.py`: Streamlit dashboard.
- `data/`: source VIT Excel workbook and a converted Excel copy of the Apple Numbers multi-institution workbook.
- `results/`: populated by the reproducible pipeline.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
python sedn_pipeline.py --bootstraps 100
streamlit run app.py
```

## What the current prototype does

The empirical analysis uses six harmonised variables: gender, study year, peer-smoker count, free-cigarette offer, social-spot visits and current smoking status. CGPA is excluded because the multi-institution sheet contains inconsistent grading scales and free-text responses, making direct cross-cohort comparison unsafe. The VIT questionnaire uses Mamu Gali visits; the other cohort uses off-campus social-spot visit categories. Binned answers in the multi-institution cohort are represented by category midpoints where applicable. This is a pragmatic harmonisation and should be checked against the original questionnaire/codebook before publication.

Networks are estimated using a Gaussian graphical model with graphical-lasso regularisation. Edge weights are precision-matrix-derived partial correlations. This is a tractable baseline for the prototype, not a final claim that all variables are continuous Gaussian measurements. The small second cohort makes regularisation and stability analysis particularly important.

## Critical interpretation constraints

1. The relative selection function is analyst-specified. We do not know the actual participant inclusion probabilities. Inverse relative weights therefore define sensitivity scenarios, not valid design weights.
2. The scenario score uses peer-smoker count, free-cigarette offers and social-spot visits. The scenario grid includes both directions to avoid assuming that recruitment necessarily favoured higher-exposure participants.
3. The VIT cohort was recruited in person around Mamu Gali, but the exact respondent-selection mechanism is unknown. The multi-institution sample has a different recruitment structure. The common-target assumption is not verifiable from these data.
4. The differential envelope is the range across the chosen paired scenario grid. It is not a confidence interval, p-value, identification region guaranteed by theory, or causal effect.
5. Bootstrap edge-selection frequency measures sampling stability and is kept separate from selection-scenario sensitivity.
6. The surrogate model is trained only on synthetic experiments where the data-generating process is known. It is an emulator for scenario-level envelope width, not a model trained to predict participant smoking.
7. The 394/420 VIT `Smoking Status=1` values are retained as encoded in the workbook. Confirm the questionnaire's codebook meaning before final publication. The observed sample proportion must not be reported as VIT-wide smoking prevalence.
8. No retrospective ethics approval or consent claim is made by this code. Document the actual consent and ethics process independently.

## Before publication

- Verify the original response coding and the meaning of `Smoking Status=1`.
- Verify the mapping of ordinal categories to numeric midpoints.
- Consider a mixed graphical model or other estimator appropriate for mixed categorical/continuous data; document comparability and tuning.
- Run a broader simulation study with known target networks, varied selection mechanisms, sample sizes, sparsity, misspecification and positivity violations.
- Compare SEDN with unweighted estimation and established sensitivity-analysis baselines.
- Pre-specify plausible scenario sets with substantive justification rather than choosing them after seeing results.
- Report the non-probability sampling limitations and avoid causal/population claims.
