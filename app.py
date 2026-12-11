import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).parent
RES = ROOT / "results"

st.set_page_config(page_title="SEDN v2 Explorer", layout="wide")
st.title("SEDN v2 | Selection sensitivity network explorer")
st.caption(
    "Exploratory mixed questionnaire network analysis. Selection scenarios are "
    "hypothetical, not estimated inclusion probabilities."
)

def load_json(filename):
    path = RES / filename
    return json.loads(path.read_text()) if path.exists() else None

def load_csv(filename):
    path = RES / filename
    return pd.read_csv(path) if path.exists() else None

summary = load_json("run_summary_v2.json")
audit = load_json("data_audit_v2.json")

if summary is None:
    st.warning("Run the pipeline first: python sedn_v2.py --bootstraps 200 --simulations 200")
    st.stop()

col1, col2, col3 = st.columns(3)
col1.metric("VIT complete cases", summary["n_complete"]["VIT"])
col2.metric("Multi institution complete cases", summary["n_complete"]["Multi institution"])
surrogate_metrics = summary.get("surrogate", {})
r2 = surrogate_metrics.get("random_forest_R2")
col3.metric("Surrogate test R²", f"{r2:.3f}" if isinstance(r2, (int, float)) else "N/A")

st.success("VIT coding confirmed: 1 = smoker, 0 = non-smoker. Signed comparisons are enabled.")

tabs = st.tabs([
    "Network comparison",
    "Selection sensitivity",
    "Differential envelopes",
    "Cohort comparison",
    "ML surrogate"
])

with tabs[0]:
    cohort = st.selectbox("Cohort", ["VIT", "Multi institution"], key="network_cohort")
    filename = f'{cohort.lower().replace("-", "_")}_baseline_v2.csv'
    path = RES / filename

    if not path.exists():
        st.error(f"Missing {filename}. Re run sedn_v2.py.")
    else:
        net = pd.read_csv(path, index_col=0)
        st.subheader(f"{cohort}: baseline partial association network")
        st.dataframe(net.style.format("{:.4f}"), use_container_width=True)

        edge_rows = []
        for i, node1 in enumerate(net.columns):
            for node2 in net.columns[i + 1:]:
                weight = float(net.loc[node1, node2])
                edge_rows.append({
                    "edge": f"{node1} — {node2}",
                    "node_1": node1,
                    "node_2": node2,
                    "weight": weight,
                    "absolute_weight": abs(weight)
                })

        edges = pd.DataFrame(edge_rows).sort_values("absolute_weight", ascending=False)
        nonzero = int((edges["absolute_weight"] > 1e-6).sum())
        selected = int((edges["absolute_weight"] > 0.05).sum())
        m1, m2, m3 = st.columns(3)
        m1.metric("Possible edges", len(edges))
        m2.metric("Non zero estimated edges", nonzero)
        m3.metric("Edges with |weight| > 0.05", selected)

        if selected <= 2:
            st.warning(
                "This network is very sparse at the current graphical lasso alpha. "
                "That may reflect strong regularisation; it does not show that the "
                "other variables have no relationships. Compare a pre specified "
                "alpha sensitivity analysis before interpreting this network."
            )

        st.plotly_chart(
            px.bar(
                edges.head(15).sort_values("absolute_weight"),
                x="weight", y="edge", orientation="h",
title="Largest absolute baseline edge weights",
                labels={"weight": "Partial association weight", "edge": "Variable pair"}
            ),
            use_container_width=True
        )

with tabs[1]:
    cohort = st.selectbox("Sensitivity cohort", ["VIT", "Multi institution"], key="sens_cohort")
    sens = load_csv("edge_sensitivity_v2.csv")

    if sens is None:
        st.error("Missing edge_sensitivity_v2.csv. Re run the pipeline.")
    elif "cohort" not in sens.columns:
        st.error(
            "This is an older sensitivity file without a cohort column. "
            "The corrected pipeline now preserves cohort labels. Re run "
            "python sedn_v2.py to regenerate it."
        )
        st.write("Columns currently found:", sens.columns.tolist())
    else:
        cohort_sens = sens.loc[sens["cohort"] == cohort].copy()
        if cohort_sens.empty:
            st.info(f"No sensitivity rows found for {cohort}. Re-run the pipeline.")
        else:
            cohort_sens["edge"] = cohort_sens["node_1"] + " — " + cohort_sens["node_2"]
            cohort_sens = cohort_sens.sort_values("envelope_width", ascending=False)
            st.subheader(f"{cohort}: edge sensitivity across specified scenarios")
            st.dataframe(cohort_sens, use_container_width=True)
            st.plotly_chart(
                px.bar(
                    cohort_sens.head(15).sort_values("envelope_width"),
                    x="envelope_width", y="edge", orientation="h",
                    title="Largest edge sensitivity envelope widths",
                    labels={"envelope_width": "Envelope width", "edge": "Variable pair"}
                ),
                use_container_width=True
            )

with tabs[2]:
    diff = load_csv("differential_envelopes_signed_v2.csv")
    if diff is None:
        st.error("Missing differential_envelopes_signed_v2.csv. Re run the pipeline.")
    else:
        st.subheader("Paired differential edge envelopes")
        st.caption(
            "Difference is Multi-institution minus VIT. Each envelope uses matched "
            "gamma/direction scenarios across the two cohorts. These are scenario "
            "ranges, not confidence intervals."
        )
        required = {
            "node_1", "node_2", "differential_envelope_min",
            "differential_envelope_max", "differential_envelope_width", "excludes_zero"
        }
        if not required.issubset(diff.columns):
            st.error(f"Differential file is missing columns: {sorted(required - set(diff.columns))}")
        else:
            diff = diff.copy()
            diff["edge"] = diff["node_1"] + " — " + diff["node_2"]
            diff = diff.sort_values("differential_envelope_width", ascending=False)
            st.dataframe(diff, use_container_width=True)

            plot = diff.sort_values("differential_envelope_width")
            fig = px.scatter(
                plot, x="differential_envelope_min", y="edge",
                error_x=plot["differential_envelope_max"] - plot["differential_envelope_min"],
                title="Differential edge sensitivity envelopes",
                labels={"differential_envelope_min": "Multi institution minus VIT", "edge": "Variable pair"}
            )
            fig.add_vline(x=0, line_dash="dash", line_color="red")
            st.plotly_chart(fig, use_container_width=True)
            st.caption(
                "`excludes_zero` describes sign stability over the specified paired scenarios only; "
                "it is not a significance test or a probability."
            )

with tabs[3]:
    comp = load_csv("cohort_comparison_signed_v2.csv")
    if comp is None:
        st.error("Missing cohort_comparison_signed_v2.csv. Re run the pipeline.")
    else:
        st.subheader("Baseline cohort comparison")
        st.caption(
            "Signed edge weights are compared using the confirmed VIT coding "
            "(1 = smoker, 0 = non-smoker). Differences are descriptive and "
            "should not be interpreted causally."
        )
        if "signed_difference_multi_minus_vit" in comp.columns:
            comp = comp.sort_values(
                "signed_difference_multi_minus_vit",
                key=lambda s: s.abs(), ascending=False
            )
        st.dataframe(comp, use_container_width=True)


with tabs[4]:
    metrics = summary.get("surrogate", {})
    st.subheader("Random-forest surrogate: synthetic experiments only")
    st.json(metrics)
    st.caption(
        "The surrogate predicts simulation level mean edge envelope width. "
        "It is not trained to predict individual smoking behaviour."
    )
    sim = load_csv("surrogate_simulation_data_v2.csv")
    if sim is None:
        st.warning("surrogate_simulation_data_v2.csv is missing.")
    else:
        st.dataframe(sim.head(20), use_container_width=True)

with st.expander("Data audit and limitations"):
    if audit is not None:
        st.json(audit)
    else:
        st.warning("data_audit_v2.json not found.")
    
