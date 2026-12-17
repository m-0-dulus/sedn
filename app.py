import json
from pathlib import Path
import pandas as pd
import numpy as np
import plotly.express as px
import streamlit as st

ROOT=Path(__file__).parent
RES=ROOT/"results"
st.set_page_config(page_title="SEDN | Research Explorer",layout="wide")
st.title("SEDN | Selection sensitivity network explorer")
st.caption("Research prototype. The current Gaussian copula graphical-lasso estimator is exploratory for mixed binary, ordinal and count variables.")

def csv(name):
    p=RES/name
    return pd.read_csv(p) if p.exists() else None
def js(name):
    p=RES/name
    return json.loads(p.read_text()) if p.exists() else None

summary=js("run_summary_v2.json")
if summary is None:
    st.warning("Run `python sedn_v2.py` from the project root first.")
    st.stop()
audit=js("data_audit_v2.json")

c1,c2=st.columns(2)
c1.metric("Multi-institution complete cases",summary["n_complete"]["Multi-institution"])
c2.metric("Bootstrap replicates / cohort",summary["bootstraps"])

tabs=st.tabs(["Networks","Selection sensitivity","Differential envelopes","Uncertainty","VIT smoker subnetwork","Estimator validation","Surrogate model","Audit"])

with tabs[0]:
    cohort="Multi-institution"
    fn="multi_institution_baseline_v2.csv"
    net=csv(fn)
    if net is not None:
        first_col=net.columns[0]
        if str(first_col).startswith("Unnamed:") or first_col.lower() in {"variable", "node", "index"}:
            net=net.set_index(first_col)
        net.index.name="variable"
        st.subheader(f"{cohort} baseline partial-association approximation")
        st.dataframe(net.style.format("{:.4f}"),use_container_width=True)
        es=[]
        for i,a in enumerate(net.columns):
            for b in net.columns[i+1:]:
                es.append({"edge":f"{a} — {b}","weight":net.loc[a,b],"abs_weight":abs(net.loc[a,b])})
        ed=pd.DataFrame(es).sort_values("abs_weight",ascending=False)
        st.plotly_chart(px.bar(ed.head(15).sort_values("abs_weight"),x="weight",y="edge",orientation="h",
                               title="Largest absolute baseline weights"),use_container_width=True)
    else: st.warning(f"Missing {fn}")

with tabs[1]:
    sens=csv("edge_sensitivity_v2.csv")
    scen=csv("scenario_edge_weights_v2.csv")
    if sens is None or scen is None:
        st.warning("Run the pipeline to create edge_sensitivity_v2.csv and scenario_edge_weights_v2.csv.")
    else:
        cohort=st.selectbox("Sensitivity cohort",["VIT","Multi-institution"],key="s_cohort")
        d=sens[sens.cohort==cohort].copy()
        sd=scen[scen.cohort==cohort].copy()
        st.subheader("Scenario selection diagnostics")
        st.caption("Scenario selection frequency is calculated across the prespecified gamma/direction scenarios. An edge is counted as selected when its absolute estimated weight exceeds the chosen threshold. This is a descriptive threshold, not a significance test.")
        threshold=st.slider("Absolute edge-weight threshold for scenario selection",min_value=0.01,max_value=0.20,value=0.05,step=0.005,help="An edge counts as selected when |edge weight| is greater than this value.")
        sd["selected"]=sd.edge_weight.abs()>threshold
        scenario_rows=[]
        for (a,b),g in sd.groupby(["node_1","node_2"],sort=True):
            chosen=g.loc[g.selected,"edge_weight"]
            signs=set(np.sign(chosen.to_numpy()).astype(int)) if len(chosen) else set()
            n_selected=int(g.selected.sum()); n_total=int(len(g)); freq=n_selected/n_total if n_total else 0.0
            if n_selected==0: classification="Persistently absent"
            elif n_selected<n_total: classification="Intermittently selected"
            elif len(signs)>1: classification="Selection-sensitive (sign reversal)"
            else: classification="Stable nonzero"
            scenario_rows.append({"node_1":a,"node_2":b,"n_selected_scenarios":n_selected,"n_scenarios":n_total,"scenario_selection_frequency":freq,"scenario_classification":classification})
        scen_summary=pd.DataFrame(scenario_rows)
        d=d.merge(scen_summary,on=["node_1","node_2"],how="left",validate="one_to_one")
        d["edge"]=d.node_1+" — "+d.node_2
        st.markdown("**Scenario-level edge classification**")
        order=["Stable nonzero","Selection-sensitive (sign reversal)","Intermittently selected","Persistently absent"]
        counts=d["scenario_classification"].value_counts().reindex(order,fill_value=0).rename_axis("classification").reset_index(name="edge_count")
        st.dataframe(counts,use_container_width=True,hide_index=True)
        classes=st.multiselect("Show classifications",options=order,default=order,key="scenario_class_filter")
        nonzero_only=st.checkbox("Show only edges nonzero in the baseline network",value=False)
        display=d[d.scenario_classification.isin(classes)].copy()
        if nonzero_only: display=display[display.baseline_weight.abs()>threshold]
        display=display.sort_values(["scenario_selection_frequency","envelope_width"],ascending=[True,False])
        cols=["edge","scenario_classification","n_selected_scenarios","n_scenarios","scenario_selection_frequency","baseline_weight","envelope_min","envelope_max","envelope_width","bootstrap_selection_frequency"]
        st.dataframe(display[cols],use_container_width=True,hide_index=True)
        st.download_button("Download scenario classification table",display[cols].to_csv(index=False),f"{cohort.lower().replace('-','_')}_scenario_classification.csv","text/csv")
        st.markdown("**Scenario selection frequency by edge**")
        freq_fig=px.bar(display.sort_values("scenario_selection_frequency"),x="scenario_selection_frequency",y="edge",color="scenario_classification",orientation="h",range_x=[0,1],title="Fraction of prespecified scenarios in which each edge is selected")
        st.plotly_chart(freq_fig,use_container_width=True)
        st.markdown("**Selection-scenario envelope widths**")
        st.caption("Envelope width measures the range of signed edge weights across scenarios. A zero-width edge may be persistently absent; consult its classification above.")
        env=display.sort_values("envelope_width",ascending=False)
        n=st.slider("Number of edges in envelope-width chart",1,max(1,len(env)),min(15,max(1,len(env))),key="env_n")
        st.plotly_chart(px.bar(env.head(n).sort_values("envelope_width"),x="envelope_width",y="edge",orientation="h",title="Selection-scenario envelope widths"),use_container_width=True)
        st.caption("Bootstrap selection frequency is a separate respondent-resampling diagnostic at gamma=0. Scenario selection frequency is calculated across hypothetical selection scenarios. Neither is the probability that an edge is truly present.")

with tabs[2]:
    diff=csv("differential_envelopes_signed_v2.csv")
    if diff is not None:
        st.caption("Definition: Multi-institution minus VIT. Each difference is formed only after exact pairing on gamma, direction, scenario ID and edge. Envelopes are scenario ranges, not confidence intervals.")
        d=diff.copy(); d["edge"]=d.node_1+" — "+d.node_2
        st.dataframe(d,use_container_width=True)
        fig=px.scatter(d,x="differential_envelope_min",y="edge",
                       error_x=d.differential_envelope_max-d.differential_envelope_min,
                       color="sign_robustness",title="Paired differential scenario envelopes")
        fig.add_vline(x=0,line_dash="dash",line_color="red")
        st.plotly_chart(fig,use_container_width=True)
        st.caption("Zero is included when lower ≤ 0 ≤ upper, including exact zero endpoints.")
        paired=csv("paired_differential_scenarios_v2.csv")
        if paired is not None:
            with st.expander("Inspect paired scenario-level differences"): st.dataframe(paired,use_container_width=True)
    else: st.warning("Differential envelope file missing.")

with tabs[3]:
    sens=csv("edge_sensitivity_v2.csv")
    boot=csv("bootstrap_edge_weights_v2.csv")
    if sens is not None:
        cohort=st.selectbox("Uncertainty cohort",["VIT","Multi-institution"],key="u_cohort")
        d=sens[sens.cohort==cohort].copy()
        st.subheader("Sampling uncertainty: baseline bootstrap")
        st.caption("Percentile intervals and selection frequency come from respondent-level bootstrap resampling at gamma=0.")
        st.dataframe(d[["node_1","node_2","baseline_weight","bootstrap_mean","bootstrap_sd","bootstrap_ci_low","bootstrap_ci_high","bootstrap_selection_frequency"]],use_container_width=True)
        st.subheader("Selection-scenario variation")
        st.caption("These min/max values vary across the prespecified gamma/direction scenarios. They are not sampling confidence intervals.")
        st.dataframe(d[["node_1","node_2","envelope_min","envelope_max","envelope_width"]],use_container_width=True)
        if boot is not None:
            st.download_button("Download bootstrap edge draws",boot[boot.cohort==cohort].to_csv(index=False),
                               f"{cohort.lower()}_bootstrap_draws.csv","text/csv")

with tabs[4]:
    net=csv("vit_smoker_baseline_exploratory.csv")
    ed=csv("vit_smoker_edges_exploratory.csv")
    if net is not None:
        st.subheader("VIT smoker-only exploratory subnetwork")
        st.caption("Restricted to respondents coded as smokers. This is an exploratory rank-Gaussian partial-association approximation, not a validated mixed graphical model.")
        n=net.set_index(net.columns[0])
        st.dataframe(n.style.format("{:.4f}"),use_container_width=True)
        if ed is not None:
            ed["edge"]=ed.node_1+" — "+ed.node_2
            ed["abs_weight"]=ed.edge_weight.abs()
            st.dataframe(ed.sort_values("abs_weight",ascending=False),use_container_width=True)
    else: st.warning("Run pipeline to generate smoker-only results.")

with tabs[5]:
    b=csv("estimator_benchmark_summary.csv")
    raw=csv("estimator_benchmark_repeated_cv.csv")
    st.subheader("Matched simulation benchmark")
    st.caption("The exact original SEDN v1 baseline estimator and the v2 rank-Gaussian estimator are evaluated on identical simulated datasets and repeated splits.")
    if b is not None: st.dataframe(b,use_container_width=True)
    if raw is not None:
        st.plotly_chart(px.box(raw,x="method",y="edge_f1",points="outliers",title="Edge F1 across simulation × repeated-CV splits"),use_container_width=True)
        st.plotly_chart(px.box(raw,x="method",y="edge_weight_mae",points="outliers",title="Edge-weight MAE across matched splits"),use_container_width=True)

with tabs[6]:
    st.subheader("SEDN differential-envelope surrogate")
    sm=js("surrogate_metrics_v2.json")
    cv=csv("surrogate_cross_validation_scores_v2.csv")
    train=csv("surrogate_simulation_training_data_v2.csv")
    model_path=RES/"sedn_surrogate_v2.joblib"
    if sm is not None and model_path.exists():
        st.caption("Two random-forest emulators trained only on synthetic paired-cohort simulations: one predicts differential-envelope width and the other predicts whether the envelope excludes zero. These models do not predict smoking behaviour or individual risk.")
        c1,c2,c3=st.columns(3)
        c1.metric("Synthetic simulations",sm["simulation_count"])
        c2.metric("Width MAE",f'{sm["width_mae_mean"]:.4f} ± {sm["width_mae_sd"]:.4f}')
        c3.metric("Sign balanced accuracy",f'{sm["sign_balanced_accuracy_mean"]:.3f}')
        st.markdown("**Regression: differential-envelope width**")
        st.write(f'MAE: {sm["width_mae_mean"]:.4f} | RMSE: {sm["width_rmse_mean"]:.4f} | Mean held-out R²: {sm["width_r2_mean"]:.3f}')
        st.markdown("**Classification: sign robustness**")
        st.write(f'F1: {sm["sign_f1_mean"]:.3f} | ROC-AUC: {sm["sign_roc_auc_mean"]:.3f} | Brier score: {sm["sign_brier_mean"]:.3f} | Positive class fraction: {sm["sign_positive_fraction"]:.3f}')
        st.info("Sign robustness = 1 when the complete paired differential envelope lies strictly above or below zero. An envelope touching zero is classified as non-robust.")
        if cv is not None:
            st.plotly_chart(px.box(cv.melt(id_vars=["fold"],var_name="metric",value_name="score"),x="metric",y="score",points="all",title="Grouped holdout performance across repeats"),use_container_width=True)
            st.dataframe(cv,use_container_width=True)
        if train is not None:
            st.dataframe(train.head(20),use_container_width=True)
            st.download_button("Download synthetic surrogate training data",train.to_csv(index=False),"surrogate_training_data.csv","text/csv")
        st.json(sm)
    else:
        st.warning("Surrogate outputs are not present yet. Run the updated pipeline to generate them.")

with tabs[7]:
    if audit: st.json(audit)
    st.json(summary)
    st.warning("Do not describe the Gaussian-copula approximation as a fully specified mixed graphical model. A dedicated mixed-data estimator (for example, an appropriately specified MGM implementation) still needs independent validation before publication.")
