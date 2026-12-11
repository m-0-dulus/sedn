from __future__ import annotations
import argparse, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, norm
from sklearn.covariance import graphical_lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
import joblib

FEATURES = ["gender_male","study_year","peer_smoker_count","free_cigarette","social_visits","smoking_status"]
SELECT_VARS = ["peer_smoker_count","free_cigarette","social_visits"]

def _midpoint(v, mapping=None):
    if pd.isna(v): return np.nan
    s=str(v).strip().lower().replace("–","-").replace("—","-")
    if mapping and s in mapping: return float(mapping[s])
    if s in {"no","never","never smoked","none","na","n/a","nah","-",""}: return 0.0 if s in {"no","never","never smoked","none"} else np.nan
    import re
    nums=re.findall(r"\d+(?:\.\d+)?",s.replace(",",""))
    if len(nums)>=2: return (float(nums[0])+float(nums[1]))/2
    if len(nums)==1: return float(nums[0])
    return np.nan

def load_vit(path):
    d=pd.read_excel(path)
    required=["Gender","Year","Peer Smokers Count","Received Free Cigarette","Smoking Status","Mamu Gali Visits (Weekly)"]
    miss=[c for c in required if c not in d]
    if miss: raise ValueError(f"Missing VIT columns: {miss}")
    out=pd.DataFrame({
      "gender_male":d["Gender"].astype(str).str.lower().str.strip().map({"male":1,"female":0}),
      "study_year":pd.to_numeric(d["Year"],errors="coerce"),
      "peer_smoker_count":pd.to_numeric(d["Peer Smokers Count"],errors="coerce"),
      "free_cigarette":pd.to_numeric(d["Received Free Cigarette"],errors="coerce"),
      "social_visits":pd.to_numeric(d["Mamu Gali Visits (Weekly)"],errors="coerce"),
      "smoking_status":pd.to_numeric(d["Smoking Status"],errors="coerce")})
    return out, d

def load_multi(path):
    d=pd.read_excel(path,header=1)
    d=d.loc[:,~d.columns.astype(str).str.startswith("Unnamed")]
    cols=list(d.columns)
    def col(prefix):
        z=[c for c in cols if str(c).lower().startswith(prefix)]
        if not z: raise ValueError(f"Could not locate field: {prefix}")
        return z[0]
    peer=col("how many people in your immediate friend group")
    visits=col("how many times per week do you visit off campus")
    out=pd.DataFrame({
      "gender_male":d[col("what is your gender")].astype(str).str.lower().str.strip().map({"male":1,"female":0}),
      "study_year":d[col("which year of your undergraduate")].map(lambda x: _midpoint(x,{"1st":1,"2nd":2,"3rd":3,"4th":4})),
      "peer_smoker_count":d[peer].map(lambda x:_midpoint(x,{"none":0,"no one":0})),
      "free_cigarette":d[col("have you ever been offered a free cigarette")].astype(str).str.lower().str.strip().map({"yes":1,"no":0}),
      "social_visits":d[visits].map(lambda x:_midpoint(x,{"0":0,"1-2":1.5,"3-5":4,"6-10":8,"6-9":7.5,"10":10,"10+":11})),
      "smoking_status":d[col("do you currently smoke")].astype(str).str.lower().str.strip().map({"yes":1,"no":0})})
    return out,d

def audit(df, raw, cohort):
    return {"cohort":cohort,"n_rows":len(df),"n_complete_common_variables":int(df.dropna().shape[0]),
      "missing_by_variable":df.isna().sum().to_dict(),
      "unique_values":{c:sorted([str(x) for x in df[c].dropna().unique()])[:30] for c in df},
      "raw_smoking_status_counts":{str(k):int(v) for k,v in raw.iloc[:,0:0].shape and []} if False else None}

def complete(df):
    return df.replace([np.inf,-np.inf],np.nan).dropna().reset_index(drop=True)

def normal_scores(x):
    z=np.empty_like(x,dtype=float)
    n=len(x)
    for j in range(x.shape[1]):
        r=rankdata(x[:,j],method="average")
        u=(r-0.5)/n
        z[:,j]=norm.ppf(np.clip(u,1e-5,1-1e-5))
    return z

def weighted_corr(z,w):
    w=np.asarray(w,float); w=w/w.sum()
    mu=(z*w[:,None]).sum(0)
    a=z-mu
    cov=(a*w[:,None]).T@a
    sd=np.sqrt(np.maximum(np.diag(cov),1e-10))
    corr=cov/np.outer(sd,sd)
    corr=(corr+corr.T)/2
    np.fill_diagonal(corr,1.0)
    return corr

def fit_network(x, alpha=.08, weights=None):
    z=normal_scores(x.to_numpy(float))
    if weights is None: weights=np.ones(len(z))/len(z)
    corr=weighted_corr(z,weights)
    corr=.98*corr+.02*np.eye(corr.shape[0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _,prec=graphical_lasso(emp_cov=corr,alpha=float(alpha),max_iter=500,tol=1e-5)
    d=np.sqrt(np.maximum(np.diag(prec),1e-12))
    pc=-prec/np.outer(d,d)
    np.fill_diagonal(pc,0)
    return pd.DataFrame(pc,index=x.columns,columns=x.columns)

def scenario_weights(x,gamma,direction,variables=SELECT_VARS):
    z=x[variables].to_numpy(float)
    z=normal_scores(z)
    score=z.mean(axis=1)
    lw=-float(gamma)*int(direction)*score
    lw-=lw.max()
    w=np.exp(lw)
    return w/w.sum()

def edges(net,cohort,scenario):
    rows=[]
    for i,a in enumerate(net.columns):
      for j in range(i+1,len(net.columns)):
        b=net.columns[j]
        rows.append({"cohort":cohort,"scenario":scenario,"node_1":a,"node_2":b,"edge_weight":float(net.iloc[i,j])})
    return rows

def run_cohort(x,cohort,alpha,bootstraps,seed,gamma_max):
    rng=np.random.default_rng(seed)
    gammas=np.linspace(0,gamma_max,5)
    nets={}; allrows=[]
    for g in gammas:
      for direction in ([1] if np.isclose(g,0) else [-1,1]):
        w=None if np.isclose(g,0) else scenario_weights(x,g,direction)
        label=f"gamma={g:.3f};direction={direction:+d}"
        net=fit_network(x,alpha,w); nets[label]=net
        allrows += edges(net,cohort,label)
    baseline=nets["gamma=0.000;direction=+1"]
    edf=pd.DataFrame(allrows)
    sens=edf.groupby(["cohort","node_1","node_2"]).edge_weight.agg(
        envelope_min="min", envelope_max="max"
    ).reset_index()
    sens["envelope_width"]=sens.envelope_max-sens.envelope_min
    sens["baseline_weight"]=[baseline.loc[r.node_1,r.node_2] for r in sens.itertuples()]
    boot=[]
    for b in range(bootstraps):
      idx=rng.integers(0,len(x),len(x))
      nb=fit_network(x.iloc[idx].reset_index(drop=True),alpha)
      for a,c in zip(sens.node_1,sens.node_2):
        boot.append((a,c,abs(nb.loc[a,c])>.05))
    bdf=pd.DataFrame(boot,columns=["node_1","node_2","selected"])
    freq=bdf.groupby(["node_1","node_2"]).selected.mean().rename("bootstrap_selection_frequency").reset_index()
    sens=sens.merge(freq,on=["node_1","node_2"])
    return baseline,edf,sens

def simulate_surrogate(n_sim=1000,seed=2026,alpha=.08):
    rng=np.random.default_rng(seed); rec=[]
    p=len(FEATURES)
    for sid in range(n_sim):
      n=int(rng.integers(100,601))
      A=np.zeros((p,p))
      for i in range(p):
       for j in range(i+1,p):
        if rng.random()<rng.uniform(.12,.55): A[i,j]=A[j,i]=rng.uniform(-.35,.35)
      ev=np.linalg.eigvalsh(A); A=A/(max(abs(ev).max(),1)*1.2)
      cov=np.linalg.inv(np.eye(p)-A)
      cov=cov/np.sqrt(np.outer(np.diag(cov),np.diag(cov)))
      X=rng.multivariate_normal(np.zeros(p),cov,n)
      X=pd.DataFrame(X,columns=FEATURES)
      for c in ["gender_male","free_cigarette","smoking_status"]:
       X[c]=(X[c]>X[c].median()).astype(float)
      for c in ["study_year","peer_smoker_count","social_visits"]:
       X[c]=pd.qcut(X[c].rank(method="first"),q=4,labels=False).astype(float)
      X=(X-X.mean())/X.std().replace(0,1)
      gamma=float(rng.uniform(.3,2.0))
      z=normal_scores(X.to_numpy())
      score=z[:,[2,3,4]].mean(axis=1)
      mats=[]
      for g in np.linspace(0,gamma,3):
       for direction in ([1] if g==0 else [-1,1]):
        if g==0: w=None
        else:
         lw=-g*direction*score; lw-=lw.max(); w=np.exp(lw); w/=w.sum()
        mats.append(fit_network(X,alpha,w).to_numpy())
      st=np.stack(mats); upper=np.triu_indices(p,1)
      target=float(np.mean((st.max(0)-st.min(0))[upper]))
      rec.append({"n":n,"p":p,"true_density":float(np.mean(np.abs(A[upper])>1e-8)),
       "mean_abs_true_edge":float(np.mean(np.abs(A[upper]))),"gamma_max":gamma,
       "selection_score_sd":float(np.std(score)),"baseline_density":float(np.mean(np.abs(st[0][upper])>.05)),
       "mean_abs_baseline_edge":float(np.mean(np.abs(st[0][upper]))),
       "target_mean_envelope_width":target})
    sim=pd.DataFrame(rec)
    features=[c for c in sim if c!="target_mean_envelope_width"]
    train,test=train_test_split(sim,test_size=.25,random_state=seed)
    model=RandomForestRegressor(n_estimators=400,min_samples_leaf=3,max_features=.9,random_state=seed,n_jobs=-1)
    model.fit(train[features],train.target_mean_envelope_width)
    pred=model.predict(test[features])
    baseline=DummyRegressor(strategy="mean").fit(train[features],train.target_mean_envelope_width)
    bp=baseline.predict(test[features])
    metrics={"simulation_experiments":n_sim,"train_n":len(train),"test_n":len(test),
      "random_forest_R2":float(r2_score(test.target_mean_envelope_width,pred)),
      "random_forest_MAE":float(mean_absolute_error(test.target_mean_envelope_width,pred)),
      "dummy_R2":float(r2_score(test.target_mean_envelope_width,bp)),
      "dummy_MAE":float(mean_absolute_error(test.target_mean_envelope_width,bp)),
      "note":"Synthetic experiments only. Surrogate predicts simulation level mean envelope width, not participant smoking behaviour."}
    return model,sim,metrics,features

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--vit",default="data/vit_cohort.xlsx"); ap.add_argument("--multi",default="data/multi_institution_cohort.xlsx")
    ap.add_argument("--out",default="results"); ap.add_argument("--alpha",type=float,default=.08)
    ap.add_argument("--bootstraps",type=int,default=200); ap.add_argument("--gamma-max",type=float,default=1.5)
    ap.add_argument("--simulations",type=int,default=200); ap.add_argument("--seed",type=int,default=2026)
    args=ap.parse_args(); out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    vraw,vr=load_vit(args.vit); mraw,mr=load_multi(args.multi)
    v=complete(vraw); m=complete(mraw)
    audit_data={"VIT":{"n_raw":len(vraw),"n_complete":len(v),"missing":vraw.isna().sum().to_dict(),
       "smoking_status_raw_counts":{str(k):int(val) for k,val in vr["Smoking Status"].value_counts(dropna=False).items()},
       "smoking_status_semantics":"CONFIRMED BY USER: 1=smoker, 0=non-smoker."},
      "Multi-institution":{"n_raw":len(mraw),"n_complete":len(m),"missing":mraw.isna().sum().to_dict(),
       "smoking_status_raw_counts":{str(k):int(val) for k,val in mr[[c for c in mr if str(c).lower().startswith("do you currently smoke")][0]].value_counts(dropna=False).items()},
       "smoking_status_semantics":"Yes=1, No=0 from explicit questionnaire labels."},
      "common_variables":FEATURES,"estimator":"Gaussian copula rank score graphical lasso; exploratory mixed ordinal/binary approximation",
      "limitations":["VIT smoking status coding confirmed by user: 1=smoker, 0=non-smoker.",
      "Ordinal/count categories are represented by empirical rank scores; ties affect the latent Gaussian approximation.",
      "Common target population is an assumption, not established by these data.",
      "Sensitivity weights are hypothetical scenarios, not estimated inclusion probabilities."]}
    (out/"data_audit_v2.json").write_text(json.dumps(audit_data,indent=2,default=str))
    all_sens=[]; all_edges=[]; baseline={}
    for k,x in [("VIT",v),("Multi institution",m)]:
      net,edf,sens=run_cohort(x,k,args.alpha,args.bootstraps,args.seed,args.gamma_max)
      baseline[k]=net; all_edges.append(edf); all_sens.append(sens)
      net.to_csv(out/f"{k.lower().replace('-','_')}_baseline_v2.csv")
    pd.concat(all_edges).to_csv(out/"scenario_edge_weights_v2.csv",index=False)
    sensall=pd.concat(all_sens); sensall.to_csv(out/"edge_sensitivity_v2.csv",index=False)
    va=baseline["VIT"]; ma=baseline["Multi institution"]
    dif=[]
    for i,a in enumerate(FEATURES):
      for b in FEATURES[i+1:]:
       dif.append({"edge":f"{a} — {b}","weight_vit":float(va.loc[a,b]),
        "weight_multi":float(ma.loc[a,b]),"signed_difference_multi_minus_vit":float(ma.loc[a,b]-va.loc[a,b]),
        "abs_weight_vit":float(abs(va.loc[a,b])),"abs_weight_multi":float(abs(ma.loc[a,b])),
        "abs_magnitude_difference":float(abs(ma.loc[a,b])-abs(va.loc[a,b])),
        "coding_status":"VIT 1=smoker, 0=non-smoker; user-confirmed"})
    pd.DataFrame(dif).to_csv(out/"cohort_comparison_signed_v2.csv",index=False)
    se=pd.concat(all_edges,ignore_index=True)
    wide=se.pivot_table(index=["scenario","node_1","node_2"],columns="cohort",values="edge_weight").reset_index()
    wide["difference_multi_minus_vit"]=wide["Multi-institution"]-wide["VIT"]
    de=wide.groupby(["node_1","node_2"]).difference_multi_minus_vit.agg(
       differential_envelope_min="min",differential_envelope_max="max").reset_index()
    de["differential_envelope_width"]=de.differential_envelope_max-de.differential_envelope_min
    de["excludes_zero"]=(de.differential_envelope_min>0)|(de.differential_envelope_max<0)
    de.to_csv(out/"differential_envelopes_signed_v2.csv",index=False)
    model,sim,metrics,features=simulate_surrogate(args.simulations,args.seed,args.alpha)
    sim.to_csv(out/"surrogate_simulation_data_v2.csv",index=False)
    joblib.dump({"model":model,"features":features},out/"sedn_surrogate_v2.joblib")
    (out/"surrogate_metrics_v2.json").write_text(json.dumps(metrics,indent=2))
    summary={"alpha":args.alpha,"bootstraps":args.bootstraps,"gamma_max":args.gamma_max,
      "n_complete":{"VIT":len(v),"Multi institution":len(m)},"surrogate":metrics,
      "coding_confirmation":"VIT 1=smoker, 0=non-smoker; confirmed by user. Signed comparisons are enabled."}
    (out/"run_summary_v2.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))

if __name__=="__main__": main()
