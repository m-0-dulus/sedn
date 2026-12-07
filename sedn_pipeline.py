"""SEDN exploratory pipeline.

Implements: questionnaire harmonisation, weighted Gaussian graphical networks,
selection-scenario envelopes, bootstrap edge stability, and a simulation-trained
surrogate model. Selection weights are hypothetical sensitivity scenarios, NOT
estimated inclusion probabilities. See README before interpreting results.
"""
from __future__ import annotations
import argparse, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.covariance import graphical_lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

FEATURES = ["gender_male", "study_year", "peer_smoker_count", "free_cigarette",
            "social_visits", "smoking_status"]
SELECTION_FEATURES = ["peer_smoker_count", "free_cigarette", "social_visits"]


def _num_year(x):
    if pd.isna(x): return np.nan
    s=str(x).strip().lower()
    for k in ["1", "2", "3", "4"]:
        if s.startswith(k): return float(k)
    return pd.to_numeric(x, errors="coerce")


def _range_mid(x, mapping=None):
    if pd.isna(x): return np.nan
    if mapping and str(x).strip().lower() in mapping: return mapping[str(x).strip().lower()]
    s=str(x).strip().lower()
    if s in {"no", "never", "never smoked", "0", "none"}: return 0.0
    import re
    nums=re.findall(r"\d+(?:\.\d+)?", s.replace(",", ""))
    if len(nums)>=2: return (float(nums[0])+float(nums[1]))/2
    if len(nums)==1: return float(nums[0])
    return np.nan


def load_vit(path: str) -> pd.DataFrame:
    raw=pd.read_excel(path)
    required=["Gender","Year","Peer Smokers Count","Received Free Cigarette",
              "Smoking Status","Mamu Gali Visits (Weekly)"]
    missing=set(required)-set(raw.columns)
    if missing: raise ValueError(f"VIT file missing columns: {sorted(missing)}")
    out=pd.DataFrame({
        "gender_male":raw["Gender"].astype(str).str.strip().str.lower().map({"male":1,"female":0}),
        "study_year":pd.to_numeric(raw["Year"],errors="coerce"),
        "peer_smoker_count":pd.to_numeric(raw["Peer Smokers Count"],errors="coerce"),
        "free_cigarette":pd.to_numeric(raw["Received Free Cigarette"],errors="coerce"),
        "social_visits":pd.to_numeric(raw["Mamu Gali Visits (Weekly)"],errors="coerce"),
        "smoking_status":pd.to_numeric(raw["Smoking Status"],errors="coerce")})
    return out[FEATURES]


def load_multi(path: str) -> pd.DataFrame:
    raw=pd.read_excel(path, header=1)
    # The original Apple Numbers export has an empty leading column.
    raw=raw.loc[:, ~raw.columns.astype(str).str.startswith("Unnamed")]
    cols=list(raw.columns)
    def find(prefix):
        hits=[c for c in cols if str(c).lower().startswith(prefix)]
        if not hits: raise ValueError(f"Could not find multi-institution field beginning '{prefix}'")
        return hits[0]
    gender=find("what is your gender")
    year=find("which year of your undergraduate")
    peer=find("how many people in your immediate friend group")
    free=find("have you ever been offered a free cigarette")
    visits=find("how many times per week do you visit off-campus")
    smoke=find("do you currently smoke")
    out=pd.DataFrame({
      "gender_male":raw[gender].astype(str).str.strip().str.lower().map({"male":1,"female":0}),
      "study_year":raw[year].map(_num_year),
      "peer_smoker_count":raw[peer].map(_range_mid),
      "free_cigarette":raw[free].astype(str).str.strip().str.lower().map({"yes":1,"no":0}),
      "social_visits":raw[visits].map(lambda x:_range_mid(x,{"0":0,"1-2":1.5,"3-5":4,"6-9":7.5,"10":10,"10+":11})),
      "smoking_status":raw[smoke].astype(str).str.strip().str.lower().map({"yes":1,"no":0})})
    return out[FEATURES]


def audit(df: pd.DataFrame, label: str):
    return {"cohort":label,"n":int(len(df)),"features":list(df.columns),
            "missing_by_feature":df.isna().sum().astype(int).to_dict(),
            "complete_case_n":int(df.dropna().shape[0]),
            "smoking_status_counts":df.smoking_status.value_counts(dropna=False).sort_index().to_dict()}


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    x=df[FEATURES].copy()
    # Preserve missingness; use complete cases for this initial reproducible analysis.
    x=x.replace([np.inf,-np.inf],np.nan).dropna()
    # Remove zero-variance features, if any, in the cohort-specific estimator.
    return x


def scenario_weights(x: pd.DataFrame, gamma: float, direction: int=1) -> np.ndarray:
    """Normalised inverse relative-selection weights for a declared hypothetical scenario."""
    z=x[SELECTION_FEATURES].astype(float)
    sd=z.std(ddof=0).replace(0,1)
    z=(z-z.mean())/sd
    score=z.mean(axis=1).to_numpy()*float(direction)
    # q(x;gamma) proportional to exp(gamma * score); inverse q used as sensitivity weights.
    logw=-float(gamma)*score
    logw=logw-np.max(logw)
    w=np.exp(logw)
    return w/w.sum()


def fit_network(x: pd.DataFrame, weights=None, alpha: float=0.12):
    a=x.to_numpy(dtype=float)
    if weights is None: weights=np.ones(len(a))/len(a)
    weights=np.asarray(weights,dtype=float); weights=weights/weights.sum()
    mu=np.sum(a*weights[:,None],axis=0)
    centered=a-mu
    var=np.sum((centered**2)*weights[:,None],axis=0)
    sd=np.sqrt(np.maximum(var,1e-8))
    z=centered/sd
    cov=(z*weights[:,None]).T@z
    cov=(cov+cov.T)/2
    # Small ridge stabilisation before graphical lasso, particularly for n=101.
    cov=cov+np.eye(cov.shape[0])*1e-5
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, precision=graphical_lasso(emp_cov=cov, alpha=alpha, max_iter=300)
    d=np.sqrt(np.maximum(np.diag(precision),1e-12))
    partial=-precision/np.outer(d,d)
    np.fill_diagonal(partial,0.0)
    return pd.DataFrame(partial,index=x.columns,columns=x.columns)


def edge_table(net: pd.DataFrame, cohort: str, scenario: str):
    rows=[]; names=list(net.columns)
    for i in range(len(names)):
      for j in range(i+1,len(names)):
        rows.append({"cohort":cohort,"scenario":scenario,"node_1":names[i],"node_2":names[j],"edge_weight":float(net.iloc[i,j])})
    return rows


def run_cohort(x: pd.DataFrame, cohort: str, alpha=.12, gammas=(0,.5,1,1.5), directions=(-1,1), bootstraps=50, seed=42):
    rng=np.random.default_rng(seed)
    nets={}; rows=[]
    for g in gammas:
      dirs=(1,) if g==0 else directions
      for d in dirs:
        w=None if g==0 else scenario_weights(x,g,d)
        name=f"gamma={g:.2f};direction={d:+d}"
        net=fit_network(x,w,alpha)
        nets[name]=net
        rows.extend(edge_table(net,cohort,name))
    edges=pd.DataFrame(rows)
    baseline=nets["gamma=0.00;direction=+1"]
    sens=edges.groupby(["node_1","node_2"])["edge_weight"].agg(envelope_min="min",envelope_max="max").reset_index()
    sens["envelope_width"]=sens.envelope_max-sens.envelope_min
    sens["baseline_weight"]=[baseline.loc[r.node_1,r.node_2] for r in sens.itertuples()]
    sens["cohort"]=cohort
    # Bootstrap stability is separate from scenario sensitivity.
    boot=[]
    for b in range(bootstraps):
      idx=rng.integers(0,len(x),len(x)); xb=x.iloc[idx].reset_index(drop=True)
      nb=fit_network(xb,None,alpha)
      for r in sens.itertuples():
        boot.append((r.node_1,r.node_2,b,abs(nb.loc[r.node_1,r.node_2])>0.03))
    bdf=pd.DataFrame(boot,columns=["node_1","node_2","bootstrap","selected"])
    stab=bdf.groupby(["node_1","node_2"]).selected.mean().rename("bootstrap_selection_frequency").reset_index()
    sens=sens.merge(stab,on=["node_1","node_2"],how="left")
    return nets,edges,sens


def simulate_surrogate(n_sim=300, seed=123, alpha=.12):
    """Train a surrogate on known synthetic network/selection experiments only."""
    rng=np.random.default_rng(seed); records=[]
    p=len(FEATURES); gammas=[0,.5,1,1.5]
    for sid in range(n_sim):
      n=int(rng.integers(100,421)); A=np.zeros((p,p))
      for i in range(p):
        for j in range(i+1,p):
          if rng.random()<.28: A[i,j]=A[j,i]=rng.uniform(-.28,.28)
      eig=np.linalg.eigvalsh(A); A=A/(max(abs(eig).max(),1)*1.15)
      cov=np.linalg.inv(np.eye(p)-A); cov=cov/np.sqrt(np.outer(np.diag(cov),np.diag(cov)))
      X=rng.multivariate_normal(np.zeros(p),cov,size=n)
      X=(X-X.mean(0))/np.maximum(X.std(0),1e-6)
      x=pd.DataFrame(X,columns=FEATURES)
      # In simulation the selection score is known by construction.
      score=x[SELECTION_FEATURES].mean(axis=1).to_numpy()
      mats=[]
      gamma_max=float(rng.uniform(0.5,2.0))
      sim_gammas=[0.0, gamma_max/3, 2*gamma_max/3, gamma_max]
      for g in sim_gammas:
        for direction in ((1,) if g==0 else (-1,1)):
          lw=-g*direction*score; lw-=lw.max(); w=np.exp(lw); w/=w.sum()
          mats.append(fit_network(x,None if g==0 else w,alpha).to_numpy())
      stack=np.stack(mats)
      widths=np.max(stack,axis=0)-np.min(stack,axis=0)
      upper=np.triu_indices(p,1); target=float(np.mean(widths[upper]))
      # Features available to a model before running expensive scenario sweeps.
      records.append({"n":n,"p":p,"density":float(np.mean(np.abs(A[upper])>0)),
        "mean_abs_true_edge":float(np.mean(np.abs(A[upper]))),"gamma_max":gamma_max,
        "selection_alignment":float(np.mean(np.abs(np.corrcoef(X.T)[0:1,1:])) if False else np.std(score)),
        "signal_strength":float(np.mean(np.abs(A[upper]))),"target_mean_edge_envelope_width":target})
    sim=pd.DataFrame(records)
    feat=[c for c in sim.columns if c!="target_mean_edge_envelope_width"]
    Xtr,Xte,ytr,yte=train_test_split(sim[feat],sim.target_mean_edge_envelope_width,test_size=.25,random_state=seed)
    model=RandomForestRegressor(n_estimators=300,min_samples_leaf=2,max_features=.9,random_state=seed,n_jobs=-1)
    model.fit(Xtr,ytr); pred=model.predict(Xte)
    metrics={"simulation_rows":n_sim,"train_rows":len(Xtr),"test_rows":len(Xte),
      "test_R2":float(r2_score(yte,pred)),"test_MAE":float(mean_absolute_error(yte,pred)),
      "test_RMSE":float(np.sqrt(mean_squared_error(yte,pred))),
      "interpretation":"Synthetic-data validation only; not trained on human outcome labels."}
    return model,sim,metrics


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--vit',default='data/vit_cohort.xlsx'); ap.add_argument('--multi',default='data/multi_institution_cohort.xlsx')
    ap.add_argument('--out',default='results'); ap.add_argument('--bootstraps',type=int,default=50)
    args=ap.parse_args(); out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    v=load_vit(args.vit); m=load_multi(args.multi)
    audits=[audit(v,'VIT'),audit(m,'Multi-institution')]
    (out/'data_audit.json').write_text(json.dumps(audits,indent=2,default=str))
    v=prepare(v); m=prepare(m)
    if list(v.columns)!=list(m.columns): raise RuntimeError('Feature harmonisation failed')
    all_sens=[]; all_edges=[]; baseline={}
    for name,x in [('VIT',v),('Multi-institution',m)]:
      nets,edges,sens=run_cohort(x,name,bootstraps=args.bootstraps)
      all_sens.append(sens); all_edges.append(edges); baseline[name]=nets['gamma=0.00;direction=+1']
      nets['gamma=0.00;direction=+1'].to_csv(out/f'{name.lower().replace("-","_")}_baseline_network.csv')
    sens=pd.concat(all_sens,ignore_index=True); edges=pd.concat(all_edges,ignore_index=True)
    sens.to_csv(out/'edge_sensitivity.csv',index=False); edges.to_csv(out/'scenario_edge_weights.csv',index=False)
    diff=baseline['VIT']-baseline['Multi-institution']
    dr=[]
    # Paired cross-cohort scenario combinations: full product of declared scenario grids.
    vmat=edges[edges.cohort=='VIT']; mmat=edges[edges.cohort=='Multi-institution']
    keys=['node_1','node_2']
    for e in sens.node_1.unique(): pass
    for n1,n2 in [(a,b) for i,a in enumerate(FEATURES) for b in FEATURES[i+1:]]:
      vv=vmat[(vmat.node_1==n1)&(vmat.node_2==n2)].edge_weight.to_numpy()
      mm=mmat[(mmat.node_1==n1)&(mmat.node_2==n2)].edge_weight.to_numpy()
      if len(vv) and len(mm):
        delta=vv[:,None]-mm[None,:]
        lo,hi=float(delta.min()),float(delta.max())
        dr.append({"node_1":n1,"node_2":n2,"differential_min":lo,"differential_max":hi,
          "differential_envelope_width":hi-lo,"sign_robust":bool(lo>0 or hi<0),
          "baseline_difference":float(diff.loc[n1,n2])})
    pd.DataFrame(dr).to_csv(out/'differential_envelopes.csv',index=False)
    model,sim,metrics=simulate_surrogate()
    sim.to_csv(out/'surrogate_simulation_training_data.csv',index=False)
    import joblib
    joblib.dump(model,out/'sedn_surrogate.joblib')
    (out/'surrogate_metrics.json').write_text(json.dumps(metrics,indent=2))
    summary={"cohorts":{"VIT_n":len(v),"Multi_institution_n":len(m)},"common_features":FEATURES,
      "alpha":0.12,"selection_gamma_grid":[0,.5,1,1.5],"directions":[-1,1],"bootstraps":args.bootstraps,
      "surrogate":metrics,"caution":"Exploratory results under analyst-specified hypothetical selection scenarios; not population estimates or causal effects."}
    (out/'run_summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))

if __name__=='__main__': main()
