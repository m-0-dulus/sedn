from __future__ import annotations
import argparse, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, norm
from sklearn.covariance import graphical_lasso
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import RepeatedKFold, cross_validate
import joblib

FEATURES = ["gender_male","study_year","peer_smoker_count","free_cigarette","social_visits","smoking_status"]
SELECT_VARS = ["peer_smoker_count","free_cigarette","social_visits"]
SMOKER_VARS = ["gender_male","study_year","peer_smoker_count","free_cigarette",
               "stress_score","cigarettes_per_day","weekly_tobacco_spend","cgpa","social_visits"]

def _midpoint(v, mapping=None):
    if pd.isna(v): return np.nan
    s=str(v).strip().lower().replace("–","-").replace("—","-")
    if mapping and s in mapping: return float(mapping[s])
    if s in {"no","never","never smoked","none","no one"}: return 0.0
    if s in {"na","n/a","nah","-",""}: return np.nan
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
    common=pd.DataFrame({
      "gender_male":d["Gender"].astype(str).str.lower().str.strip().map({"male":1,"female":0}),
      "study_year":pd.to_numeric(d["Year"],errors="coerce"),
      "peer_smoker_count":pd.to_numeric(d["Peer Smokers Count"],errors="coerce"),
      "free_cigarette":pd.to_numeric(d["Received Free Cigarette"],errors="coerce"),
      "social_visits":pd.to_numeric(d["Mamu Gali Visits (Weekly)"],errors="coerce"),
      "smoking_status":pd.to_numeric(d["Smoking Status"],errors="coerce")})
    smoker=pd.DataFrame({
      "gender_male":common.gender_male, "study_year":common.study_year,
      "peer_smoker_count":common.peer_smoker_count, "free_cigarette":common.free_cigarette,
      "stress_score":pd.to_numeric(d["Stress Score PSS10"],errors="coerce"),
      "cigarettes_per_day":pd.to_numeric(d["Cigarettes Per Day"],errors="coerce"),
      "weekly_tobacco_spend":pd.to_numeric(d["Weekly Tobacco Spend"],errors="coerce"),
      "cgpa":pd.to_numeric(d["CGPA"],errors="coerce"),
      "social_visits":common.social_visits})
   
    smoker=smoker.loc[common.smoking_status.eq(1)].reset_index(drop=True)
    return common,d,smoker

def load_multi(path):
    d=pd.read_excel(path,header=1)
    d=d.loc[:,~d.columns.astype(str).str.startswith("Unnamed")]
    cols=list(d.columns)
    def col(prefix):
        z=[c for c in cols if str(c).lower().startswith(prefix)]
        if not z: raise ValueError(f"Could not locate field: {prefix}")
        return z[0]
    peer=col("how many people in your immediate friend group")
    visits=col("how many times per week do you visit off-campus")
    out=pd.DataFrame({
      "gender_male":d[col("what is your gender")].astype(str).str.lower().str.strip().map({"male":1,"female":0}),
      "study_year":d[col("which year of your undergraduate")].map(lambda x:_midpoint(x,{"1st":1,"2nd":2,"3rd":3,"4th":4})),
      "peer_smoker_count":d[peer].map(lambda x:_midpoint(x,{"none":0,"no one":0})),
      "free_cigarette":d[col("have you ever been offered a free cigarette")].astype(str).str.lower().str.strip().map({"yes":1,"no":0}),
      "social_visits":d[visits].map(lambda x:_midpoint(x,{"0":0,"1-2":1.5,"3-5":4,"6-10":8,"6-9":7.5,"10":10,"10+":11})),
      "smoking_status":d[col("do you currently smoke")].astype(str).str.lower().str.strip().map({"yes":1,"no":0})})
    return out,d

def complete(df):
    return df.replace([np.inf,-np.inf],np.nan).dropna().reset_index(drop=True)

def normal_scores(x):
    z=np.empty_like(x,dtype=float); n=len(x)
    for j in range(x.shape[1]):
        r=rankdata(x[:,j],method="average")
        z[:,j]=norm.ppf(np.clip((r-.5)/n,1e-5,1-1e-5))
    return z

def weighted_corr(z,w=None):
    if w is None: w=np.ones(len(z))/len(z)
    w=np.asarray(w,float); w=w/w.sum()
    mu=(z*w[:,None]).sum(0); a=z-mu
    cov=(a*w[:,None]).T@a
    sd=np.sqrt(np.maximum(np.diag(cov),1e-10))
    corr=cov/np.outer(sd,sd); corr=(corr+corr.T)/2
    np.fill_diagonal(corr,1)
    return corr

def fit_network(x, alpha=.08, weights=None, estimator="copula"):
    vals=x.to_numpy(float)
    if estimator=="copula":
        z=normal_scores(vals)
    elif estimator=="pearson":
        z=(vals-np.mean(vals,axis=0))/(np.std(vals,axis=0,ddof=0)+1e-10)
    else:
        raise ValueError("estimator must be 'copula' or 'pearson'")
    corr=weighted_corr(z,weights)
    corr=.98*corr+.02*np.eye(corr.shape[0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _,prec=graphical_lasso(emp_cov=corr,alpha=float(alpha),max_iter=500,tol=1e-5)
    d=np.sqrt(np.maximum(np.diag(prec),1e-12))
    pc=-prec/np.outer(d,d); np.fill_diagonal(pc,0)
    return pd.DataFrame(pc,index=x.columns,columns=x.columns)

def scenario_weights(x,gamma,direction,variables=SELECT_VARS):
    z=normal_scores(x[variables].to_numpy(float))
    score=z.mean(axis=1)
    lw=-float(gamma)*int(direction)*score; lw-=lw.max()
    w=np.exp(lw); return w/w.sum()

def scenario_grid(gamma_max, n_gamma):
    gs=np.linspace(0,float(gamma_max),int(n_gamma))
    
    return [(float(g),int(d)) for g in gs for d in ([1] if np.isclose(g,0) else [-1,1])]

def edge_long(net,cohort,gamma,direction):
    rows=[]
    for i,a in enumerate(net.columns):
        for b in net.columns[i+1:]:
            rows.append({"cohort":cohort,"gamma":gamma,"direction":direction,
                         "scenario_id":f"g={gamma:.8f}|d={direction:+d}",
                         "node_1":a,"node_2":b,"edge_weight":float(net.loc[a,b])})
    return rows

def run_cohort(x,cohort,alpha,bootstraps,seed,gamma_max,n_gamma):
    rng=np.random.default_rng(seed)
    scenarios=scenario_grid(gamma_max,n_gamma)
    allrows=[]; baseline=None; boot_baseline=[]
    for gamma,direction in scenarios:
        w=None if np.isclose(gamma,0) else scenario_weights(x,gamma,direction)
        net=fit_network(x,alpha,w,"copula")
        if np.isclose(gamma,0): baseline=net.copy()
        allrows.extend(edge_long(net,cohort,gamma,direction))
    scen=pd.DataFrame(allrows)
    
    sens=(scen.groupby(["cohort","node_1","node_2"],as_index=False)
          .edge_weight.agg(envelope_min="min",envelope_max="max"))
    sens["envelope_width"]=sens.envelope_max-sens.envelope_min
    sens["baseline_weight"]=[baseline.loc[r.node_1,r.node_2] for r in sens.itertuples()]
    
    pairs=list(zip(sens.node_1,sens.node_2))
    for b in range(int(bootstraps)):
        idx=rng.integers(0,len(x),len(x))
        xb=x.iloc[idx].reset_index(drop=True)
        nb=fit_network(xb,alpha,None,"copula")
        for a,c in pairs:
            val=float(nb.loc[a,c])
            boot_baseline.append({"cohort":cohort,"bootstrap":b,"node_1":a,"node_2":c,"edge_weight":val})
    bdf=pd.DataFrame(boot_baseline)
    bsum=(bdf.groupby(["cohort","node_1","node_2"]).edge_weight
          .agg(bootstrap_mean="mean",bootstrap_sd="std",
               bootstrap_ci_low=lambda s:s.quantile(.025),
               bootstrap_ci_high=lambda s:s.quantile(.975)).reset_index())
    bsum["bootstrap_selection_frequency"]=bdf.assign(selected=bdf.edge_weight.abs()>.05).groupby(
        ["cohort","node_1","node_2"]).selected.mean().values
    sens=sens.merge(bsum,on=["cohort","node_1","node_2"],how="left")
    sens["scenario_envelope_is_not_bootstrap_ci"]=True
    return baseline,scen,sens,bdf

def make_differential(scenarios):
   
    vit=scenarios.query("cohort == 'VIT'").drop(columns="cohort")
    multi=scenarios.query("cohort == 'Multi-institution'").drop(columns="cohort")
    keys=["scenario_id","gamma","direction","node_1","node_2"]
    paired=vit.merge(multi,on=keys,suffixes=("_vit","_multi"),validate="one_to_one")
    if len(paired)!=len(vit) or len(paired)!=len(multi):
        raise ValueError("Paired scenario mismatch: cohorts do not have identical scenario/edge keys.")
    paired["difference_multi_minus_vit"]=paired.edge_weight_multi-paired.edge_weight_vit
    rows=[]
    for (a,b),g in paired.groupby(["node_1","node_2"]):
        lo=float(g.difference_multi_minus_vit.min()); hi=float(g.difference_multi_minus_vit.max())
        rows.append({"node_1":a,"node_2":b,"difference_definition":"Multi-institution minus VIT",
                     "n_paired_scenarios":len(g),"differential_envelope_min":lo,
                     "differential_envelope_max":hi,"differential_envelope_width":hi-lo,
                     "includes_zero":bool(lo<=0.0<=hi),
                     "excludes_zero":bool(hi<0.0 or lo>0.0),
                     "sign_robustness":"positive" if lo>0 else ("negative" if hi<0 else "crosses_zero")})
    return pd.DataFrame(rows),paired

def fit_network_v1_exact(x, alpha=.08):
    """Original SEDN v1 baseline estimator: weighted-standardised covariance + graphical lasso."""
    a=x.to_numpy(dtype=float)
    w=np.ones(len(a))/len(a)
    mu=np.sum(a*w[:,None],axis=0)
    centered=a-mu
    var=np.sum((centered**2)*w[:,None],axis=0)
    sd=np.sqrt(np.maximum(var,1e-8))
    z=centered/sd
    cov=(z*w[:,None]).T@z
    cov=(cov+cov.T)/2
    cov=cov+np.eye(cov.shape[0])*1e-5
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _,prec=graphical_lasso(emp_cov=cov,alpha=float(alpha),max_iter=300)
    d=np.sqrt(np.maximum(np.diag(prec),1e-12))
    pc=-prec/np.outer(d,d)
    np.fill_diagonal(pc,0.0)
    return pd.DataFrame(pc,index=x.columns,columns=x.columns)


def simulate_surrogate(n_sim=300, seed=123, alpha=.08, repeats=5, folds=5):
    """Synthetic-only RF surrogate for mean edge-envelope width; never trained on participant outcomes."""
    rng=np.random.default_rng(seed); records=[]; p=len(FEATURES)
    upper=np.triu_indices(p,1)
    for sid in range(int(n_sim)):
        n=int(rng.integers(100,421)); A=np.zeros((p,p))
        for i in range(p):
            for j in range(i+1,p):
                if rng.random()<.28: A[i,j]=A[j,i]=rng.uniform(-.28,.28)
        eig=np.linalg.eigvalsh(A); A=A/(max(abs(eig).max(),1)*1.15)
        cov=np.linalg.inv(np.eye(p)-A)
        cov=cov/np.sqrt(np.outer(np.diag(cov),np.diag(cov)))
        X=rng.multivariate_normal(np.zeros(p),cov,size=n)
        X=(X-X.mean(0))/np.maximum(X.std(0),1e-6)
        x=pd.DataFrame(X,columns=FEATURES)
        score=x[SELECT_VARS].mean(axis=1).to_numpy()
        gamma_max=float(rng.uniform(.5,2.0)); gs=[0.,gamma_max/3,2*gamma_max/3,gamma_max]
        mats=[]
        for g in gs:
            for direction in ((1,) if g==0 else (-1,1)):
                if g==0: w=None
                else:
                    lw=-g*direction*score; lw-=lw.max(); w=np.exp(lw); w/=w.sum()
                mats.append(fit_network(x,alpha,w,'pearson').to_numpy())
        stack=np.stack(mats); widths=np.max(stack,axis=0)-np.min(stack,axis=0)
        target=float(np.mean(widths[upper]))
        records.append({"n":n,"p":p,"true_edge_density":float(np.mean(np.abs(A[upper])>1e-10)),
          "mean_abs_true_edge":float(np.mean(np.abs(A[upper]))),"gamma_max":gamma_max,
          "selection_score_sd":float(np.std(score)),"target_mean_edge_envelope_width":target})
    sim=pd.DataFrame(records)
    features=[c for c in sim.columns if c!="target_mean_edge_envelope_width"]
    X=sim[features]; y=sim.target_mean_edge_envelope_width
    model=RandomForestRegressor(n_estimators=300,min_samples_leaf=2,max_features=.9,random_state=seed,n_jobs=1)
    cv=RepeatedKFold(n_splits=int(folds),n_repeats=int(repeats),random_state=seed)
    scores=cross_validate(model,X,y,cv=cv,scoring={"r2":"r2","mae":"neg_mean_absolute_error","rmse":"neg_root_mean_squared_error"},n_jobs=-1)
    model.fit(X,y)
    metrics={"simulation_rows":int(n_sim),"cv_folds":int(folds),"cv_repeats":int(repeats),
      "cv_r2_mean":float(np.mean(scores['test_r2'])),"cv_r2_sd":float(np.std(scores['test_r2'],ddof=1)),
      "cv_mae_mean":float(-np.mean(scores['test_mae'])),"cv_mae_sd":float(np.std(-scores['test_mae'],ddof=1)),
      "cv_rmse_mean":float(-np.mean(scores['test_rmse'])),"cv_rmse_sd":float(np.std(-scores['test_rmse'],ddof=1)),
      "target":"Mean edge-wise selection-scenario envelope width in synthetic networks",
      "interpretation":"Synthetic simulation emulator only. Not trained on human respondents and not a smoking-risk or individual-outcome predictor."}
    cvrows=pd.DataFrame({"fold_score_r2":scores['test_r2'],"fold_score_mae":-scores['test_mae'],"fold_score_rmse":-scores['test_rmse']})
    return model,sim,metrics,cvrows


def simulate_benchmark(n_sim=100,seed=2026,alpha=.08,repeats=5,folds=5):
    """Matched DGP benchmark: exact original v1 estimator vs v2 rank-Gaussian estimator."""
    rng=np.random.default_rng(seed); rows=[]
    cv=RepeatedKFold(n_splits=folds,n_repeats=repeats,random_state=seed)
    for sid in range(n_sim):
        p=6; n=int(rng.integers(160,501))
        A=np.zeros((p,p))
        for i in range(p):
            for j in range(i+1,p):
                if rng.random()<.35: A[i,j]=A[j,i]=rng.uniform(-.25,.25)
        ev=np.linalg.eigvalsh(A); A=A/(max(abs(ev).max(),1)*1.25)
        cov=np.linalg.inv(np.eye(p)-A)
        cov=cov/np.sqrt(np.outer(np.diag(cov),np.diag(cov)))
        latent=rng.multivariate_normal(np.zeros(p),cov,n)
        X=pd.DataFrame(latent,columns=FEATURES)
        
        for c in ["gender_male","free_cigarette","smoking_status"]:
            X[c]=(X[c]>np.quantile(X[c],.5)).astype(float)
        for c in ["study_year","peer_smoker_count","social_visits"]:
            X[c]=pd.qcut(X[c].rank(method="first"),4,labels=False).astype(float)
        true=(np.abs(A)>1e-10); upper=np.triu_indices(p,1)
        for fold,(tr,te) in enumerate(cv.split(X)):
            # Both methods receive exactly the same training rows.
            for method in ["sedn_v1_original","sedn_v2_copula"]:
                train=X.iloc[tr].reset_index(drop=True)
                net=(fit_network_v1_exact(train,alpha).to_numpy() if method=="sedn_v1_original"
                     else fit_network(train,alpha,None,"copula").to_numpy())
                pred=(np.abs(net)>1e-6)
                y=true[upper].astype(int); s=np.abs(net[upper])
                tp=np.sum(pred[upper]&true[upper]); fp=np.sum(pred[upper]&~true[upper]); fn=np.sum(~pred[upper]&true[upper])
                precision=tp/(tp+fp) if tp+fp else 0.0
                recall=tp/(tp+fn) if tp+fn else 0.0
                rows.append({"simulation":sid,"split":fold,"n":n,"method":method,
                  "edge_precision":precision,"edge_recall":recall,
                  "edge_f1":2*precision*recall/(precision+recall) if precision+recall else 0.0,
                  "edge_weight_mae":float(np.mean(np.abs(net[upper]-A[upper]))),
                  "sign_accuracy_nonzero":float(np.mean(np.sign(net[upper][y==1])==np.sign(A[upper][y==1]))) if y.sum() else np.nan})
    raw=pd.DataFrame(rows)
    summary=(raw.groupby("method")[["edge_precision","edge_recall","edge_f1","edge_weight_mae","sign_accuracy_nonzero"]]
             .agg(["mean","std"]).reset_index())
    summary.columns=["_".join([str(x) for x in c if str(x)]) if isinstance(c,tuple) else c for c in summary.columns]
    return raw,summary

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--vit",default="data/vit_cohort.xlsx")
    ap.add_argument("--multi",default="data/multi_institution_cohort.xlsx")
    ap.add_argument("--out",default="results")
    ap.add_argument("--alpha",type=float,default=.08)
    ap.add_argument("--bootstraps",type=int,default=200)
    ap.add_argument("--gamma-max",type=float,default=1.5)
    ap.add_argument("--n-gamma",type=int,default=5)
    ap.add_argument("--simulations",type=int,default=100)
    ap.add_argument("--cv-repeats",type=int,default=5)
    ap.add_argument("--cv-folds",type=int,default=5)
    ap.add_argument("--surrogate-simulations",type=int,default=300)
    ap.add_argument("--surrogate-cv-repeats",type=int,default=5)
    ap.add_argument("--surrogate-cv-folds",type=int,default=5)
    ap.add_argument("--seed",type=int,default=2026)
    args=ap.parse_args()
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    vraw,vr,smoker_raw=load_vit(args.vit); mraw,mr=load_multi(args.multi)
    v=complete(vraw); m=complete(mraw); smoker=complete(smoker_raw)
    audit={"VIT":{"n_raw":len(vraw),"n_complete_common":len(v),
                  "smoking_status_counts":{str(k):int(x) for k,x in vr["Smoking Status"].value_counts(dropna=False).items()},
                  "smoking_status_coding":"1=smoker, 0=non-smoker (user-confirmed)"},
           "Multi-institution":{"n_raw":len(mraw),"n_complete_common":len(m),
                  "smoking_status_counts":{str(k):int(x) for k,x in mr[[c for c in mr if str(c).lower().startswith("do you currently smoke")][0]].value_counts(dropna=False).items()}},
           "VIT_smoker_subnetwork":{"n_smokers_raw":int((vr["Smoking Status"]==1).sum()),
                  "n_complete_smoker_records":len(smoker),"variables":SMOKER_VARS},
           "common_variables":FEATURES,
           "estimator":"Exploratory Gaussian-copula rank-score graphical lasso; not a fully specified mixed graphical model.",
           "estimator_caveat":"Binary, ordinal and count variables are rank-transformed. This approximation does not provide a validated mixed-data likelihood.",
           "selection_caveat":"Weights encode hypothetical relative selection scenarios, not estimated inclusion probabilities.",
           "target_population_caveat":"Common target population is a sensitivity-analysis assumption, not identified by these data."}
    (out/"data_audit_v2.json").write_text(json.dumps(audit,indent=2))
    nets={}; scen=[]; sens=[]; boots=[]
    for cohort,x in [("VIT",v),("Multi-institution",m)]:
        net,sc,su,bu=run_cohort(x,cohort,args.alpha,args.bootstraps,args.seed,args.gamma_max,args.n_gamma)
        nets[cohort]=net; scen.append(sc); sens.append(su); boots.append(bu)
        net.to_csv(out/f"{cohort.lower().replace('-','_')}_baseline_v2.csv")
    scenall=pd.concat(scen,ignore_index=True)
    scenall.to_csv(out/"scenario_edge_weights_v2.csv",index=False)
    sensall=pd.concat(sens,ignore_index=True)
    sensall.to_csv(out/"edge_sensitivity_v2.csv",index=False)
    bootall=pd.concat(boots,ignore_index=True)
    bootall.to_csv(out/"bootstrap_edge_weights_v2.csv",index=False)
    de,paired=make_differential(scenall)
    de.to_csv(out/"differential_envelopes_signed_v2.csv",index=False)
    paired.to_csv(out/"paired_differential_scenarios_v2.csv",index=False)
    va,ma=nets["VIT"],nets["Multi-institution"]; comp=[]
    for i,a in enumerate(FEATURES):
        for b in FEATURES[i+1:]:
            comp.append({"node_1":a,"node_2":b,"weight_vit":va.loc[a,b],"weight_multi":ma.loc[a,b],
                         "signed_difference_multi_minus_vit":ma.loc[a,b]-va.loc[a,b]})
    pd.DataFrame(comp).to_csv(out/"cohort_comparison_signed_v2.csv",index=False)
    
    sm=fit_network(smoker, args.alpha, None, "copula")
    sm.to_csv(out/"vit_smoker_baseline_exploratory.csv")
    sm_edges=[]
    for i,a in enumerate(sm.columns):
        for b in sm.columns[i+1:]:
            sm_edges.append({"node_1":a,"node_2":b,"edge_weight":sm.loc[a,b]})
    pd.DataFrame(sm_edges).to_csv(out/"vit_smoker_edges_exploratory.csv",index=False)
    simraw,simsum=simulate_benchmark(args.simulations,args.seed,args.alpha,args.cv_repeats,args.cv_folds)
    simraw.to_csv(out/"estimator_benchmark_repeated_cv.csv",index=False)
    simsum.to_csv(out/"estimator_benchmark_summary.csv",index=False)
    surrogate, surrogate_data, surrogate_metrics, surrogate_cv = simulate_surrogate(
        args.surrogate_simulations,args.seed+17,args.alpha,args.surrogate_cv_repeats,args.surrogate_cv_folds)
    surrogate_data.to_csv(out/"surrogate_simulation_training_data_v2.csv",index=False)
    surrogate_cv.to_csv(out/"surrogate_cross_validation_scores_v2.csv",index=False)
    joblib.dump(surrogate,out/"sedn_surrogate_v2.joblib")
    (out/"surrogate_metrics_v2.json").write_text(json.dumps(surrogate_metrics,indent=2))
    summary={"alpha":args.alpha,"bootstraps":args.bootstraps,"gamma_max":args.gamma_max,
             "n_gamma":args.n_gamma,"n_complete":{"VIT":len(v),"Multi-institution":len(m)},
             "n_vit_smokers_complete":len(smoker),"simulation_replicates":args.simulations,
             "cv_repeats":args.cv_repeats,"cv_folds":args.cv_folds,
             "estimator_benchmark":"Exact original SEDN v1 baseline estimator vs Gaussian-copula v2 estimator on identical simulated data and repeated splits.",
             "estimator_caveat":audit["estimator_caveat"],
             "differential_definition":"Multi-institution minus VIT; paired on exact gamma, direction, scenario_id and edge.",
             "uncertainty_note":"Bootstrap percentile intervals quantify resampling uncertainty at baseline. Scenario envelopes quantify variation over analyst-defined selection scenarios; they are not confidence intervals.",
             "surrogate":surrogate_metrics}
    (out/"run_summary_v2.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))

if __name__=="__main__": main()
