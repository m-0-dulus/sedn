<div align="center">

# SEDN

### Selection Envelope Differential Networks

**A computational framework for examining how participant-selection assumptions affect estimated behavioural networks and between-cohort contrasts.**

[Overview](#overview) · [Workflow](#workflow) · [Method](#method) · [Quick start](#quick-start) · [Dashboard](#dashboard) · [Outputs](#outputs) · [Limitations](#limitations)

![Research prototype](https://img.shields.io/badge/status-research%20prototype-orange)
![Python](https://img.shields.io/badge/python-3.10%2B-blue?logo=python)
![Streamlit](https://img.shields.io/badge/interface-Streamlit-FF4B4B?logo=streamlit)
![Domain](https://img.shields.io/badge/domain-computational%20social%20science-64748B)

</div>

---

## Overview

**What happens to an estimated behavioural network when the way participants enter a study changes?**

**Selection Envelope Differential Networks (SEDN)** is an experimental computational framework for exploring that question. It estimates cohort-specific networks, varies explicitly specified participant-selection scenarios, and summarises how individual edge estimates and between-cohort edge contrasts change across those scenarios.

The current case study examines smoking-related questionnaire data from two Indian college-student cohorts:

- **VIT cohort:** 420 complete records for the six harmonised variables used in the main cohort analysis.
- **Multi-institution cohort:** 101 collected responses, of which 86 are complete for those same six variables.
- **VIT smoker-only exploratory subset:** 394 complete smoker records used for a separate, nine-variable exploratory network.

These are questionnaire convenience cohorts with different recruitment contexts. They should not be interpreted as representative samples of Indian students, and the VIT smoker proportion is not a population prevalence estimate.

> [!IMPORTANT]
> **Research prototype, not a validated statistical package.** SEDN's estimator and selection scenarios are exploratory. Results are conditional on the specified assumptions and should not be interpreted as unbiased population networks, causal effects, or formal identification bounds.

## Workflow

```mermaid
flowchart TD
    A["Questionnaire cohorts"] --> B["Data audit and harmonisation"]
    B --> C["Cohort-specific baseline networks"]
    C --> D["Specify relative-selection scenarios"]
    D --> E["Re-estimate networks across scenarios"]
    E --> F["Edge sensitivity envelopes"]
    F --> G["Paired differential envelopes"]
    G --> H["Assess scenario sign robustness"]
    I["Synthetic data-generating experiments"] --> J["Estimator benchmark"]
    I --> K["Train and evaluate surrogate models"]
```

The implementation includes:

1. **Data audit and harmonisation** of the two questionnaire cohorts.
2. **Cohort-specific network estimation** using a rank-Gaussian (Gaussian-copula) approximation followed by graphical lasso.
3. **Selection-scenario analysis** over a prespecified grid of sensitivity parameters and directions.
4. **Differential envelopes** formed by matching the two cohorts on scenario ID, gamma, direction, and edge.
5. **Bootstrap uncertainty summaries** at the baseline scenario, kept separate from scenario variation.
6. **Synthetic simulation experiments** for estimator benchmarking and surrogate-model development.
7. **An exploratory VIT smoker-only network** using an expanded set of variables.



## Method

### Edge sensitivity envelope

For an edge $e$, let $\hat{w}_e(\gamma)$ be its estimated weight under a specified selection scenario $\gamma$. Over a scenario set $\Gamma$, the edge sensitivity envelope is:

$$
\mathcal{E}_e(\Gamma) =
\left[
\inf_{\gamma \in \Gamma} \hat{w}_e(\gamma),
\sup_{\gamma \in \Gamma} \hat{w}_e(\gamma)
\right]
$$

The envelope describes the range of estimates across the scenarios examined. Its width is a measure of scenario sensitivity, not a sampling confidence interval.

### Paired differential envelope

The implementation defines the cohort contrast as **Multi-institution minus VIT**:

$$
\Delta_e(\gamma_1,\gamma_2) = \hat{w}_{e,\mathrm{Multi}}(\gamma_2) - \hat{w}_{e,\mathrm{VIT}}(\gamma_1)
$$


The differential envelope is calculated over the explicitly paired scenario set $\Gamma_{12}$:

$$
\mathcal{D}_e(\Gamma_{12}) =
\left[
\inf_{(\gamma_1,\gamma_2)\in\Gamma_{12}}
\Delta_e(\gamma_1,\gamma_2),
\;
\sup_{(\gamma_1,\gamma_2)\in\Gamma_{12}}
\Delta_e(\gamma_1,\gamma_2)
\right]
$$

In the current implementation, cohort scenarios are paired using the same scenario ID, gamma, and direction. This is a restricted scenario design; it does not explore every possible cohort-specific combination.

- If the envelope includes zero (including an endpoint equal to zero), the contrast is **not sign-robust** over the specified scenarios.
- If the envelope lies strictly above or below zero, the contrast is **sign-robust within those scenarios only**.

Neither result establishes a population-level difference.

### Scenario weights and assumptions

Scenario weights encode **hypothetical relative-selection scenarios**. They are not estimated participant inclusion probabilities. The common-target-population framing is an assumption used for sensitivity analysis; it is not identified from the questionnaire data.

The current estimator rank-transforms binary, ordinal, and count variables and applies graphical lasso to the resulting dependence approximation. This is an exploratory approximation, not a fully specified or independently validated mixed graphical model.

### Uncertainty is reported separately

The project distinguishes:

- **Bootstrap uncertainty:** respondent-level resampling at the baseline scenario, summarised using bootstrap standard deviations, percentile intervals, and edge-selection frequencies.
- **Scenario sensitivity:** variation in estimated edges over the analyst-specified selection scenarios.
- **Differential sign robustness:** whether the paired differential envelope excludes zero.

These quantities answer different questions. Scenario envelopes are not confidence intervals, and selection frequencies are not probabilities that an edge is truly present.

## Quick start

### Requirements

- Python 3.10 or later
- macOS, Linux, or Windows
- The two input cohort workbooks, stored locally (see [Data inputs and privacy](#data-inputs-and-privacy))

### 1. Clone the repository

```bash
git clone https://github.com/m-0-dulus/sedn.git
cd sedn
```

### 2. Create and activate a virtual environment

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Add the input workbooks

Place the two authorised input files in a local `data/` directory:

```text
data/
├── vit_cohort.xlsx
└── multi_institution_cohort.xlsx
```

The repository's analysis script uses these paths by default. Do not commit participant-level workbooks to a public repository unless you have verified that sharing is permitted and that the files contain no identifying or otherwise restricted information.

### 5. Run the analysis

From the repository root:

```bash
python sedn_v2.py
```

The default run uses 200 bootstrap replicates per cohort, 100 estimator-benchmark simulations, and 100 surrogate-training simulations. It writes generated outputs to `results/`.

To customise the run, for example:

```bash
python sedn_v2.py \
  --bootstraps 200 \
  --simulations 100 \
  --surrogate-simulations 100 \
  --seed 2026
```

For a quick software check rather than a final analysis run:

```bash
python sedn_v2.py --bootstraps 10 --simulations 10 \
  --cv-repeats 2 --cv-folds 3 \
  --surrogate-simulations 10 --surrogate-cv-repeats 2
```

The quick check is intended to test that the pipeline executes; its small replication counts are not suitable for reporting as final research results.

### 6. Launch the dashboard

After the analysis has generated the required files in `results/`:

```bash
python -m streamlit run app.py
```

The dashboard reads its generated artifacts from the repository's `results/` directory.

## Dashboard

The Streamlit application contains eight sections:

| Section | Purpose |
|---|---|
| **Networks** | Displays the multi-institution cohort's baseline partial-association approximation. |
| **Selection sensitivity** | Explores cohort-specific edge envelopes and scenario-level classifications, with a configurable absolute-weight threshold. |
| **Differential envelopes** | Displays paired Multi-institution-minus-VIT contrasts and their scenario envelopes. |
| **Uncertainty** | Separates baseline bootstrap summaries from selection-scenario ranges. |
| **VIT smoker subnetwork** | Shows the exploratory network restricted to complete VIT smoker records. |
| **Estimator validation** | Compares the original SEDN v1 baseline estimator with the v2 rank-Gaussian estimator on matched synthetic data and repeated splits. |
| **Surrogate model** | Reports synthetic-only regression and classification emulator metrics. |
| **Audit** | Displays data-audit and run-summary metadata. |

### Surrogate model: scope

The project includes two random-forest surrogate models trained on synthetic paired-cohort simulations:

- A regression model for **differential-envelope width**.
- A classification model for **differential sign robustness** (whether the complete envelope excludes zero).

The surrogate is an emulator of outputs from the specified synthetic simulation design. It is **not** trained on individual questionnaire responses and does not predict smoking behaviour, smoking risk, or individual outcomes.

The current saved run reports 100 synthetic simulations and 1,500 edge-level rows. Across repeated grouped holdouts, the stored summary reports mean differential-width MAE of approximately **0.0238**, mean held-out \(R^2\) of approximately **0.414**, and mean sign-robustness balanced accuracy of approximately **0.879**. These are results under the current synthetic data-generating process and validation design; they do not establish performance on real-world cohorts or under other simulation designs.

### Estimator benchmark: scope

The stored benchmark compares the original SEDN v1 baseline estimator with the v2 rank-Gaussian estimator on matched synthetic data and repeated splits. In the current saved run, their edge F1 scores and edge-weight MAE are very similar. The benchmark does not demonstrate a meaningful overall performance advantage for v2; sign recovery is also a metric that requires careful interpretation.

## Repository structure

```text
sedn/
├── data/                         # Local cohort workbooks; keep private
├── results/                      # Default pipeline output directory
├── results2/                     # Earlier/intermediate run artifacts
├── results3/                     # Saved later run artifacts
├── results_smoke/                # Small smoke-test artifacts
├── sedn_v2.py                    # Analysis and simulation pipeline
├── app.py                        # Streamlit dashboard
├── app_backup.py                 # Backup dashboard snapshot
├── requirements.txt              # Python dependencies
├── PATCH_NOTES.md                # Implementation notes
├── SMOKE_TEST_REPORT.md          # Integration smoke-test record
└── README.md
```

`results2/`, `results3/`, and `results_smoke/` are retained run-output directories. The dashboard's default path is `results/`; rerun the pipeline with its default output path to populate the files expected by `app.py`.

## Outputs

The pipeline writes the following principal artifacts to the selected output directory (default: `results/`):

| Output | Description |
|---|---|
| `data_audit_v2.json` | Cohort counts, harmonised variables, and estimator/selection caveats. |
| `run_summary_v2.json` | Run settings, complete-case counts, and summary metadata. |
| `vit_baseline_v2.csv` | VIT baseline network matrix. |
| `multi_institution_baseline_v2.csv` | Multi-institution baseline network matrix. |
| `scenario_edge_weights_v2.csv` | Edge estimates for each cohort and selection scenario. |
| `edge_sensitivity_v2.csv` | Baseline estimates, bootstrap summaries, and scenario envelope summaries. |
| `scenario_selection_summary_v2.csv` | Descriptive edge-selection classifications across scenarios. |
| `bootstrap_edge_weights_v2.csv` | Baseline respondent-bootstrap edge draws. |
| `paired_differential_scenarios_v2.csv` | Scenario-level paired cohort differences. |
| `differential_envelopes_signed_v2.csv` | Edge-wise paired differential envelopes and sign-robustness labels. |
| `cohort_comparison_signed_v2.csv` | Baseline signed edge comparison between cohorts. |
| `vit_smoker_baseline_exploratory.csv` | Exploratory VIT smoker-only network. |
| `vit_smoker_edges_exploratory.csv` | Edge list for the smoker-only network. |
| `estimator_benchmark_summary.csv` | Aggregated matched-simulation estimator benchmark. |
| `estimator_benchmark_repeated_cv.csv` | Repeated-split benchmark results. |
| `surrogate_simulation_training_data_v2.csv` | Synthetic edge-level data used to train the surrogate. |
| `surrogate_cross_validation_scores_v2.csv` | Grouped holdout surrogate evaluation metrics. |
| `surrogate_metrics_v2.json` | Surrogate performance summary and scope notes. |
| `sedn_surrogate_v2.joblib` | Saved surrogate model objects. |

## Data inputs and privacy

The analysis requires two questionnaire workbooks, but participant-level data should be handled carefully.

- Keep raw participant data out of public Git repositories unless sharing has been explicitly authorised.
- Check institutional requirements, consent conditions, and applicable privacy obligations before sharing or publishing any data.
- Remove direct identifiers and assess whether combinations of variables could make respondents identifiable.
- Do not upload raw participant data in GitHub issues, pull requests, or public discussions.
- The repository's generated aggregate outputs should also be reviewed for disclosure risk before publication.

## Limitations and interpretation

1. **Non-probability cohorts:** The cohorts have different recruitment contexts and cannot be treated as representative samples of Indian college students.
2. **Selection scenarios are hypothetical:** Relative scenario weights are not known inclusion probabilities. The results depend on the chosen scenario set and assumptions.
3. **Common target population is assumed:** The data do not identify a shared target population or the actual recruitment mechanisms.
4. **Estimator limitations:** The Gaussian-copula rank-score plus graphical-lasso estimator is exploratory for mixed binary, ordinal, and count variables. It is not a validated mixed graphical model likelihood.
5. **No causal interpretation:** Cross-sectional questionnaire associations do not establish causal effects.
6. **Scenario envelopes are not confidence intervals:** They summarise variation over specified scenarios, while bootstrap intervals describe resampling variation at the baseline.
7. **Restricted differential pairing:** The current differential analysis pairs cohorts using matched gamma, direction, scenario ID, and edge. Other cohort-specific scenario combinations are not covered.
8. **Synthetic validation is conditional:** Benchmark and surrogate metrics depend on the implemented synthetic data-generating process and should not be generalised beyond it without further evaluation.
9. **Smoker-only analysis is exploratory:** Conditioning on smoking status changes the analysed population and may alter associations; it should not be interpreted as a general student network.

## Research status

SEDN is an evolving research prototype intended to make sensitivity to participant-selection assumptions more explicit in behavioural-network comparisons. The implementation, estimator choice, scenario design, and validation strategy remain open to methodological review.

A complete software workflow is not, by itself, evidence that the proposed statistical framework is validated. Claims about methodological novelty and performance should be supported by a systematic literature review and independent simulation studies.

## Citation

A formal paper or preprint citation can be added when available. Until then, cite the repository and identify the exact commit or release used:

[https://github.com/m-0-dulus/sedn](https://github.com/m-0-dulus/sedn)

## Contributing

Methodological feedback, reproducibility checks, bug reports, and implementation suggestions are welcome. Please do not submit private participant data through issues or pull requests.

---

<div align="center">

**Ansh Sharma**

<sub>Research prototype · Reproducibility and methodological review welcome</sub>

</div>
