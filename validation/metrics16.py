"""Internal development benchmark for run_fix16.py."""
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
def score(y,p,ids, *, bootstrap_out=None):
    y=np.asarray(y,dtype=int)
    p=np.asarray(p,dtype=float)
    _,g=np.unique(ids,return_inverse=True)
    g=g.ravel()
    # Reuse the prediction ranking for each whole-beneficiary bootstrap draw.
    order=np.argsort(p,kind='stable')
    ys=y[order]
    starts=np.r_[0,np.flatnonzero(np.diff(p[order]))+1]
    def weighted(w):
        pos=np.add.reduceat(w*ys,starts)
        neg=np.add.reduceat(w*(1-ys),starts)
        return float(np.sum(pos*(np.cumsum(neg)-.5*neg))/(pos.sum()*neg.sum()))
    auc=float(roc_auc_score(y,p))
    if abs(auc-weighted(np.ones(len(y))))>1e-8:raise ValueError('Ranking mismatch')
    rng=np.random.default_rng(42)
    n=int(g.max())+1
    vals=[]
    for _ in range(500):
        w=np.bincount(rng.integers(n,size=n),minlength=n)[g[order]]
        if 0<sumpos(w,ys)<w.sum(): vals.append(weighted(w))
    if bootstrap_out is not None:
        bootstrap_out.extend(vals)
    bins=[dict(stays=len(b),observed=float(y[b].mean()),predicted=float(p[b].mean()))
          for b in np.array_split(order,10)]
    return dict(stays=len(y),people=n,auc=auc,auc_cluster_percentiles=np.percentile(vals,[2.5,97.5]).tolist(),
        ap=float(average_precision_score(y,p)),brier=float(brier_score_loss(y,p)),
        observed=float(y.mean()),predicted=float(p.mean()),top_lift=bins[-1]['observed']/float(y.mean()),deciles=bins)
def sumpos(w,y):
    return np.dot(w,y)
