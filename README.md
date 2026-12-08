<div align="center">

# SEDN

### Selection Envelope Differential Networks

**A computational framework for studying selection sensitivity in behavioural networks.**

<p>
<a href="#overview">Overview</a> · <a href="#pipeline">Pipeline</a> · <a href="#quick-start">Quick start</a> · <a href="#method">Method</a> · <a href="#caveats">Caveats</a>
</p>

<img src="https://img.shields.io/badge/status-research%20prototype-DF8B36?style=flat-square" alt="Research prototype">
<img src="https://img.shields.io/badge/python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+">
<img src="https://img.shields.io/badge/interface-Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit">
<img src="https://img.shields.io/badge/domain-computational%20social%20science-64748B?style=flat-square" alt="Computational social science">

</div>

---

<a id="overview"></a>
## 01 / Overview

**What happens to a behavioural network when the way participants enter a study changes?**

SEDN or **Selection-Envelope Differential Networks** is an experimental computational framework for examining how specified participant selection scenarios may influence estimated network edges and comparisons between cohorts.

The current application explores smoking behaviour among Indian college students using questionnaire cohorts. The broader aim is methodological: make the sensitivity of network conclusions to recruitment assumptions more explicit.

<table>
<tr>
<td width="50%" valign="top">

### Network estimation
Estimate cohort specific behavioural networks from harmonised questionnaire variables.

</td>
<td width="50%" valign="top">

### Selection sensitivity
Vary explicit selection scenarios and examine how edge estimates respond.

</td>
</tr>
<tr>
<td width="50%" valign="top">

### Differential envelopes
Summarise how between cohort edge differences vary across paired scenarios.

</td>
<td width="50%" valign="top">

### Simulation experiments
Use controlled synthetic data to examine method behaviour and benchmark alternatives.

</td>
</tr>
</table>

> [!IMPORTANT]
> **Research prototype, not a validated statistical package.** The estimators, scenario definitions, assumptions and empirical findings are still being evaluated. Results should be treated as exploratory and conditional on the specified scenarios.

<a id="pipeline"></a>
## 02 / The SEDN workflow

<div align="center">
<img src="assets/sedn_network_animation.gif" alt="Conceptual network animation illustrating edge strengths changing across selection scenarios" width="82%">
<br>
<sub><em>Conceptual illustration only, edge changes are animated for explanation and are not empirical estimates.</em></sub>
</div>

```mermaid
flowchart TD
    A["Questionnaire cohorts"] --> B["Data audit & harmonisation"]
    B --> C["Cohort specific network estimation"]
    C --> D["Specify selection scenarios"]
    D --> E["Re estimate across scenarios"]
    E --> F["Edge sensitivity envelopes"]
    F --> G["Differential edge envelopes"]
    G --> H["Assess scenario robustness"]
    I["Synthetic data experiments"] --> J["Benchmark & evaluate"]
    J --> G
    classDef input fill:#14243A,stroke:#67D9D0,color:#EAF2FF
    classDef process fill:#172B43,stroke:#8C9EFF,color:#EAF2FF
    classDef output fill:#20334A,stroke:#67D9D0,color:#EAF2FF
    class A,I input
    class B,C,D,E,J process
    class F,G,H output
```


<a id="method"></a>

## 03 / Method at a glance

For an edge *e*, SEDN examines the range of estimates produced over a specified scenario set **Γ**.

<div align="center">

**Edge sensitivity envelope**

Eₑ(Γ) = [ inf<sub>γ ∈ Γ</sub> ŵₑ(γ), sup<sub>γ ∈ Γ</sub> ŵₑ(γ) ]

</div>

For two cohorts, the differential edge is defined as:

<div align="center">

**Differential edge**

Δₑ(γ₁, γ₂) = ŵₑ,₁(γ₁) − ŵₑ,₂(γ₂)

</div>

The differential sensitivity envelope is:

<div align="center">

**Differential sensitivity envelope**

Dₑ(Γ₁₂) = [ inf<sub>(γ₁, γ₂) ∈ Γ₁₂</sub> Δₑ(γ₁, γ₂), sup<sub>(γ₁, γ₂) ∈ Γ₁₂</sub> Δₑ(γ₁, γ₂) ]

</div>

An envelope that crosses zero indicates that the sign of the estimated cohort contrast changes within the scenarios examined. An envelope that excludes zero indicates sign stability within those scenarios only.

Neither result, by itself, establishes a population-level difference or a causal effect.

## 04 / Quick start

**Requirements:** Python 3.10+, input cohort spreadsheets, and macOS, Linux or Windows.

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/<your-repository>.git
cd <your-repository>
```

### 2. Create and activate an environment

<details>
<summary><strong>macOS / Linux</strong></summary>

```bash
python3 -m venv .venv
source .venv/bin/activate
```
</details>

<details>
<summary><strong>Windows PowerShell</strong></summary>

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```
</details>

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Add the input files

```text
data/
├── vit_cohort.xlsx
└── multi_institution_cohort.xlsx
```

### 5. Run the analysis and dashboard

```bash
python sedn_v2.py --bootstraps 200 --simulations 200
python -m streamlit run app_v2.py
```

The dashboard is organised around network comparison, selection sensitivity, differential envelopes, cohort comparisons and the simulation trained surrogate.

## 05 / Repository map

> **GitHub setup:** GitHub only auto renders the repository landing page document when it is named exactly `README.md` (uppercase extension). Keep the `assets/` directory at the repository root so the relative image paths below resolve.

```text
SEDN/
├── assets/
│   ├── sedn_network_animation.gif
│   ├── cohort_network_heatmaps.png
│   └── differential_edge_envelopes.png
├── data/                  # Local input data; do not publish raw responses
├── results/               # Generated outputs
├── sedn_v2.py             # Analysis pipeline
├── app_v2.py              # Streamlit dashboard
├── requirements.txt
└── README.md
```


## 06 / Visual results

The figures below show exploratory outputs from the current analysis workflow. They are included to make the analysis easier to inspect, not as definitive evidence of population-level relationships.

### Figure 1: Cohort network comparison

<p align="center">
  <img src="results/baseline_networks.png" alt="Cohort-specific partial correlation heatmaps" width="100%">
</p>

<sub>Cohort specific partial correlation matrices. The multi institution panel in this figure is labelled as 83 complete cases; check that count against the latest data audit before treating this as the current result.</sub>

### Figure 2: Differential edge sensitivity

<p align="center">
  <img src="results/differential_envelopes.png" alt="Differential edge sensitivity envelopes" width="100%">
</p>

<sub>Differential edge sensitivity envelopes across the specified scenarios. Points indicate baseline VIT minus multi institution edge differences; horizontal segments show the corresponding scenario envelopes. These are scenario ranges, not confidence intervals.</sub>

> [!NOTE]
> **Version consistency check:** the heatmap image reports 83 complete multi-institution cases, while the latest v2 audit described in the project notes reports 86 complete cases. These images should be regenerated from the same final pipeline run before publication or presenting them as a matched set. Keep the current figures labelled as exploratory snapshots until that check is complete.

## 07 / Outputs

The pipeline writes artifacts to `results/`, including cohort specific baseline networks, scenario specific edge weights, edge wise sensitivity summaries, differential envelopes, data audits, run summaries, synthetic simulation data and surrogate evaluation metrics.

Inspect the data audit and run summary before interpreting outputs.

<a id="caveats"></a>
## 08 / Methodological caveats

1. **Selection scenarios are assumptions.** Scenario weights are not known inclusion probabilities unless supported by a defensible sampling model.
2. **Recruitment mechanisms matter.** Cohorts may differ in recruitment, composition and measurement; these differences should not automatically be attributed to selection alone.
3. **Envelopes are scenario dependent.** They are not automatically confidence intervals, formal identification bounds or probability statements.
4. **Association is not causation.** Cross-sectional questionnaire networks do not establish causal effects.
5. **The current estimator is exploratory.** The v2 implementation uses a Gaussian copula rank score approximation followed by graphical lasso. It is not a fully validated mixed graphical model.
6. **The surrogate has a narrow role.** It is trained on synthetic experiments to approximate simulation level sensitivity outcomes, not to predict individual smoking behaviour.

## 09 / Data responsibility

This README kit does not include participant level questionnaire data. Before adding or sharing any dataset, verify consent conditions, institutional requirements, privacy obligations and data sharing permissions. Do not commit names, contact details, raw responses or other potentially identifying information.

## 10 / Research roadmap

- [ ] Finalise and document the selection scenario specification
- [ ] Audit variable coding, missingness and cross cohort harmonisation
- [ ] Evaluate performance under controlled data generating processes
- [ ] Benchmark against relevant existing methods
- [ ] Separate scenario sensitivity from sampling uncertainty
- [ ] Report empirical findings with appropriate limitations

## 11 / Citation

A formal paper or preprint citation will be added when available. Until then, cite the repository URL and the exact release or commit used.

## 12 / Contributing

Methodological feedback, reproducibility checks, bug reports and implementation suggestions are welcome. Please do not submit private participant data through issues or pull requests.

---

<div align="center">

<em>By Ansh Sharma</em>

<br><br>
<sub>Research prototype · Open to methodological review · Validation ongoing</sub>

</div>
