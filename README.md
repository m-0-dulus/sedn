<div align="center">

# SEDN
### Selection-Envelope Differential Networks

**Exploring selection sensitivity and differential robustness in behavioural networks across cohorts.**

<img src="assets/sedn_network_animation.gif" alt="Animated conceptual network showing edge strengths changing across selection scenarios" width="760">

![Status](https://img.shields.io/badge/status-research%20prototype-orange)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)

</div>

---

## What is SEDN?

**SEDN** is a computational research framework for analysing how participant-selection mechanisms may affect estimated behavioural networks and comparisons between cohorts.

It explores:
- Cohort-specific behavioural network estimation.
- Scenario-based selection-sensitivity analysis.
- Edge-wise sensitivity envelopes.
- Differential network comparisons.
- Simulation-based evaluation and machine-learning surrogates.

The current empirical application investigates smoking behaviour among Indian college students.

> **Research status:** SEDN is an experimental framework under development. Its estimators, assumptions, scenario definitions and empirical findings require further validation. Sensitivity envelopes are conditional on specified scenarios; they are not automatically confidence intervals or causal effects.

## How it works

```mermaid
flowchart TD
    A[Questionnaire cohorts] --> B[Data audit and harmonisation]
    B --> C[Cohort-specific network estimation]
    C --> D[Define selection scenarios]
    D --> E[Re-estimate networks across scenarios]
    E --> F[Edge sensitivity envelopes]
    F --> G[Differential network analysis]
    G --> H[Robustness assessment]
    I[Synthetic simulations] --> J[Benchmark and validate]
    J --> G
```

## Core components

| Component | Purpose |
|---|---|
| Behavioural networks | Represent conditional associations among measured variables |
| Selection scenarios | Explore specified alternative participant-selection mechanisms |
| Sensitivity envelopes | Summarise edge estimates across scenarios |
| Differential envelopes | Summarise between-cohort edge differences across paired scenarios |
| Simulation experiments | Evaluate behaviour under controlled data-generating processes |
| ML surrogate | Approximate simulation-level sensitivity outcomes, not individual smoking behaviour |

## Repository structure

```text
SEDN/
├── assets/
│   └── sedn_network_animation.gif
├── data/                  # Add permitted datasets locally
├── results/               # Generated analysis outputs
├── sedn_v2.py
├── app_v2.py
├── requirements.txt
└── README.md
```

## Getting started

### 1. Clone

```bash
git clone https://github.com/<your-username>/<your-repository>.git
cd <your-repository>
```

### 2. Create an environment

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

### 4. Add datasets

Place the input spreadsheets in `data/` using these filenames:

```text
data/vit_cohort.xlsx
data/multi_institution_cohort.xlsx
```

Do not commit raw questionnaire responses or potentially identifiable information to a public repository. Check consent, institutional requirements and data-sharing permissions before sharing data.

### 5. Run SEDN

```bash
python sedn_v2.py --bootstraps 200 --simulations 200
```

### 6. Launch the dashboard

```bash
python -m streamlit run app_v2.py
```

The dashboard provides views for network comparison, selection sensitivity, differential envelopes, cohort comparisons and the simulation-trained surrogate.

## Outputs

The pipeline writes generated artifacts to `results/`, including:
- Cohort-specific baseline network estimates.
- Scenario-specific edge weights.
- Edge-wise sensitivity summaries.
- Differential sensitivity envelopes.
- Data audits and run summaries.
- Synthetic simulation data and surrogate evaluation metrics.

Inspect the data audit and run summary before interpreting outputs.

## Methodological cautions

1. **Selection scenarios are assumptions.** Scenario weights are not known inclusion probabilities unless supported by a defensible sampling model.
2. **Recruitment mechanisms differ.** Cohort comparisons require careful consideration of recruitment, composition and measurement differences.
3. **Envelopes are scenario-dependent.** They are not automatically confidence intervals or population identification bounds.
4. **Association is not causation.** Cross-sectional questionnaire networks do not establish causal effects.
5. **Mixed data require appropriate estimators.** The current v2 implementation uses a Gaussian-copula rank-score approximation followed by graphical lasso. This is exploratory, not a fully validated mixed graphical model.
6. **The surrogate has a limited role.** It is trained on synthetic experiments to approximate simulation-level sensitivity outcomes, not individual smoking behaviour.

## Research direction

- Define a reproducible selection-sensitivity procedure.
- Evaluate it under controlled simulations and benchmark it against relevant alternatives.
- Apply the validated procedure cautiously to independently recruited student cohorts.

## Citation

A formal publication or preprint citation will be added when available. Until then, cite the repository URL and version/commit when referring to the software.

## Contributing

Feedback on methodology, implementation, reproducibility and validation is welcome. Please do not share private participant data in issues or pull requests.

---

<div align="center">

**SEDN — studying what changes when selection changes.**

<sub>Research prototype · Methods and validation are ongoing</sub>

</div>
