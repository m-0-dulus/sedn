from pathlib import Path
import json
import pandas as pd
import streamlit as st
from sedn_pipeline import load_vit, load_multi, prepare, run_cohort, simulate_surrogate, FEATURES

st.set_page_config(page_title='SEDN Explorer',page_icon='🧬',layout='wide')
st.title('SEDN Explorer')
st.caption('Selection-Envelope Differential Networks · Exploratory research prototype')
st.warning('Selection scenarios are hypothetical sensitivity assumptions, not estimated inclusion probabilities. Results are not causal effects or population prevalence estimates.')
BASE=Path(__file__).parent
with st.sidebar:
    st.header('Analysis settings')
    gamma_max=st.slider('Maximum selection strength (γ)',0.0,2.0,1.5,0.25)
    alpha=st.slider('Graphical-lasso regularisation (α)',0.03,0.35,0.12,0.01)
    boot=st.select_slider('Bootstrap replicates',options=[0,25,50,100,200],value=50)
    run=st.button('Run SEDN analysis',type='primary',use_container_width=True)

@st.cache_data(show_spinner=False)
def load_data():
    v=prepare(load_vit(BASE/'data/vit_cohort.xlsx'))
    m=prepare(load_multi(BASE/'data/multi_institution_cohort.xlsx'))
    return v,m
v,m=load_data()
col1,col2=st.columns(2)
col1.metric('VIT cohort',f'{len(v):,} complete responses')
col2.metric('Multi-institution cohort',f'{len(m):,} complete responses')
st.subheader('Harmonised variables')
st.dataframe(pd.DataFrame({'Variable':FEATURES,'Description':['Gender (male=1)','Study year','Peer smokers (range midpoint where binned)','Free cigarette offer','Off-campus social visits / Mamu Gali visits','Current smoking status (yes=1)']}),hide_index=True,use_container_width=True)
st.caption('Only the seven variables with a defensible counterpart in both questionnaires are used in this initial cross-cohort network. PSS-10, sleep, dependence, spending and CGPA are excluded because they are not measured compatibly in both cohorts (the multi-institution CGPA field mixes scales and free-text answers).')
if run:
    with st.spinner('Estimating cohort networks, selection envelopes and bootstrap stability...'):
        results={}
        grid=[0.0]+[round(x,2) for x in [0.5,1.0,1.5,2.0] if x<=gamma_max]
        for name,x in [('VIT',v),('Multi-institution',m)]:
            nets,edges,sens=run_cohort(x,name,alpha=alpha,gammas=grid,bootstraps=boot,seed=42)
            results[name]=(nets,edges,sens)
        st.session_state['sedn_results']=results
        model,sim,metrics=simulate_surrogate(n_sim=300,seed=123,alpha=alpha)
        st.session_state['surrogate_metrics']=metrics
if 'sedn_results' not in st.session_state:
    st.info('Adjust the settings and click **Run SEDN analysis** to generate the cohort networks and sensitivity results.')
else:
    results=st.session_state['sedn_results']
    tabs=st.tabs(['Network comparison','Selection sensitivity','Differential envelopes','ML surrogate'])
    with tabs[0]:
        c=st.selectbox('Cohort',list(results.keys()))
        net=results[c][0]['gamma=0.00;direction=+1']
        st.write('Baseline partial-correlation network (precision-matrix derived).')
        st.dataframe(net.style.format('{:.3f}'),use_container_width=True)
        st.bar_chart(net.abs().sum().sort_values(ascending=False).rename('Absolute edge strength'))
    with tabs[1]:
        c=st.selectbox('Sensitivity cohort',list(results.keys()),key='sens_cohort')
        sens=results[c][2].sort_values('envelope_width',ascending=False)
        st.dataframe(sens,use_container_width=True,hide_index=True)
        st.bar_chart(sens.set_index(sens.node_1+' — '+sens.node_2).envelope_width.head(15))
    with tabs[2]:
        diff=[]
        for n1,n2 in [(a,b) for i,a in enumerate(FEATURES) for b in FEATURES[i+1:]]:
            vv=results['VIT'][1]; mm=results['Multi-institution'][1]
            vv=vv[(vv.node_1==n1)&(vv.node_2==n2)].edge_weight.to_numpy()
            mm=mm[(mm.node_1==n1)&(mm.node_2==n2)].edge_weight.to_numpy()
            if len(vv) and len(mm):
                d=vv[:,None]-mm[None,:]; lo,hi=float(d.min()),float(d.max())
                diff.append({'Edge':f'{n1} — {n2}','Lower':lo,'Upper':hi,'Width':hi-lo,'Excludes zero':lo>0 or hi<0})
        ddf=pd.DataFrame(diff).sort_values('Width',ascending=False)
        st.dataframe(ddf,use_container_width=True,hide_index=True)
        st.caption('The differential envelope spans all paired combinations in the specified scenario grids. Excluding zero means sign-stable only within this scenario set; it is not a significance test.')
    with tabs[3]:
        metrics=st.session_state.get('surrogate_metrics',{})
        st.write('Random-forest surrogate trained on synthetic SEDN experiments, not on participant labels.')
        if metrics:
            a,b,c=st.columns(3); a.metric('Simulation experiments',metrics['simulation_rows']); b.metric('Test R²',f"{metrics['test_R2']:.3f}"); c.metric('Test MAE',f"{metrics['test_MAE']:.4f}")
            st.json(metrics)
        st.info('This surrogate is a computational emulator for synthetic scenario experiments. It does not predict individual smoking behaviour and does not replace the SEDN estimator.')
