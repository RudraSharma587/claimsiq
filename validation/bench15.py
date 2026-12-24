"""Internal development benchmark for run_fix15.py."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import argparse, json, itertools, re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

ID,KEY,Y='desynpuf_id','clm_id','readmitted_30d'
def check(df,m):
    if not set(df.split.unique()) <= {'train','validation'}:
        raise ValueError('Remove test rows before export')
    if df[[ID,KEY,Y]].isna().any().any() or df.duplicated([ID,KEY]).any():
        raise ValueError('Missing keys/labels or duplicate stays')
    if df.groupby(ID).split.nunique().max()!=1:
        raise ValueError('Beneficiary crosses original splits')
    if set(df[Y].astype(float))!={0,1}: raise ValueError('Expected binary labels')
    base,num,cat=[m[k] for k in ('baseline','numeric','categorical')]
    if not base or not set(base)<=set(num) or len(set(num+cat))!=len(num+cat):
        raise ValueError('Check feature sets and duplicates')
    for c in num+cat:
        if c in [ID,KEY,Y,'split'] or re.search('readmit|next_|future|target|label|death_dt',c,re.I):
            raise ValueError('Review potential leakage: '+c)
        if c in num:
            df[c]=pd.to_numeric(df[c],errors='raise').replace([np.inf,-np.inf],np.nan)
        else: df[c]=df[c].fillna('missing').astype(str)
    return base,num,cat

PARAMS=dict(iterations=180,depth=4,learning_rate=.04,l2_leaf_reg=10,
            random_seed=42,thread_count=2,verbose=False,allow_writing_files=False)
def fit_predict(x,y,z):
    from catboost import CatBoostClassifier,Pool
    model=CatBoostClassifier(**PARAMS)
    model.fit(x,y)
    values=model.get_feature_importance(Pool(z),type='ShapValues',thread_count=2)
    raw=model.predict(z,prediction_type='RawFormulaVal')
    if not np.allclose(values.sum(axis=1),raw,atol=1e-6):
        raise ValueError('SHAP sum check failed')
    return model.predict_proba(z)[:,1],values[:,:-1]

def repeat(df,manifest,predict=fit_predict):
    _,nums,_=check(df,manifest)
    cols=[c for c in nums if c!='stay_paid']
    if len(cols)!=51: raise ValueError('Expected 51 inputs')
    y=df[Y].to_numpy(dtype=int)
    g=df[ID].to_numpy()
    oof=np.full(len(y),np.nan)
    sums={}
    auc=[]
    for i,(a,b) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(df,y,g),1):
        if set(g[a])&set(g[b]):raise ValueError('Patient overlap')
        prep=make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler())
        x=prep.fit_transform(df[cols].iloc[a])
        z=prep.transform(df[cols].iloc[b])
        p,v=predict(x,y[a],z)
        names=prep.get_feature_names_out()
        if v.shape!=(len(b),len(names)):raise ValueError('Attribution shape mismatch')
        for name,total in zip(names,np.abs(v).sum(axis=0)):
            sums[str(name)]=sums.get(str(name),0)+float(total)
        oof[b]=p
        auc.append(float(roc_auc_score(y[b],p)))
        print('Fold',i,'of 5 | AUC',round(auc[-1],5),flush=True)
    stats=dict(auc=float(np.mean(auc)),ap=float(average_precision_score(y,oof)),
               brier=float(brier_score_loss(y,oof)),prevalence=float(y.mean()),
               mean_prediction=float(oof.mean()))
    bins=[]
    for idx in np.array_split(np.argsort(oof,kind='stable'),10):
        bins.append(dict(n=len(idx),pred=float(oof[idx].mean()),observed=float(y[idx].mean())))
    stats['top_decile_lift']=bins[-1]['observed']/stats['prevalence']
    importance={k:sums[k]/len(y) for k in sorted(sums,key=sums.get,reverse=True)}
    print(json.dumps(stats,indent=2))
    print('Top inputs:',list(importance)[:10])
    return dict(summary={'fixed':stats},fold_auc=auc,features=cols,params=PARAMS,
                deciles=bins,mean_abs_shap_log_odds=importance)

def render(r):
    from html import escape
    s=r['summary']['fixed']
    top=list(r['mean_abs_shap_log_odds'].items())[:12]
    rows=''.join(f"<tr><td>{i}</td><td>{d['n']}</td><td>{d['pred']:.2%}</td><td>{d['observed']:.2%}</td></tr>" for i,d in enumerate(r['deciles'],1))
    bars=''.join(f'<p>{escape(k)} <b>{v:.4f}</b></p><div style="background:#087e80;height:8px;width:{100*v/(top[0][1] or 1):.2f}%"></div>' for k,v in top)
    return f"""<!doctype html><meta charset=utf-8><title>ClaimsIQ | Model review</title>
<style>body{{font:16px system-ui;color:#183449;max-width:970px;margin:4% auto;padding:16px}}main{{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:36px}}table{{width:100%;text-align:right}}td,th{{padding:8px;border-bottom:1px solid #ccd}}b{{float:right}}h2{{color:#067273}}p{{margin:10px 0 4px}}</style>
<strong>CLAIMSIQ / DEVELOPMENT REVIEW</strong><h1>30-day readmission · synthetic Medicare claims</h1>
<p>CatBoost · 51 inputs · five beneficiary-grouped folds · seed 42</p>
<p>{'Reference reproduced' if r['reference_matches'] else 'Warning — check reference mismatch'} · Mean ROC-AUC {s['auc']:.4f} · Average precision {s['ap']:.4f} · Brier {s['brier']:.5f}</p>
<main><section><h2>Calibration by predicted risk</h2><p>Overall predicted {s['mean_prediction']:.2%} vs observed {s['prevalence']:.2%}. Highest tenth lift {s['top_decile_lift']:.2f}×.</p>
<table><tr><th>Decile</th><th>Stays</th><th>Predicted</th><th>Observed</th></tr>{rows}</table><p>Out-of-fold predictions ranked low to high. Ties may split across groups.</p></section>
<section><h2>Top model inputs</h2><p>Mean absolute SHAP in log-odds. Missing indicators shown separately. Magnitude alone gives neither direction nor causality.</p>{bars}</section></main>
<hr>Exploratory development results only. No external validation or clinical use."""
