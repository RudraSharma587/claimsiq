"""Local CPU export. Never contacts Gemini or downloads data."""
from pathlib import Path
import sys, json, uuid, argparse
import duckdb, numpy as np, pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from scipy.special import expit
from catboost import CatBoostClassifier

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from base20 import extract,people
DATA = HERE.parent/'data'
OUT = DATA/'fix30'

def read(n,seen):
    path = {1:DATA/'claims.duckdb',2:DATA/'fix16_sample2/sample2.duckdb'}.get(n,DATA/f'fix17/sample{n}/sample{n}.duckdb')
    print('Reading Sample',n,flush=True)
    if not path.exists():
        raise SystemExit(f'Missing {path}')
    with duckdb.connect(str(path),read_only=True) as con:
        con.execute('SET threads=4')
        ids=people(con)
        if not ids or None in ids or ids & seen:
            raise ValueError('Beneficiary overlap or invalid IDs')
        seen.update(ids)
        x,f,_=extract(con,n==1)
        d=con.execute('SELECT dis9 FROM anchors9 ORDER BY idx9').df().dis9
        x=x.reset_index(drop=True)
        x['elapsed_month']=(d.dt.year-2009)*12+d.dt.month-1
        x['month_in_year']=d.dt.month
        keys=f[['desynpuf_id','clm_id']].astype(str).reset_index(drop=True)
        if len(x)!=len(d) or keys.duplicated().any() or d.isna().any():
            raise ValueError('Invalid alignment')
        return x,f.readmitted_30d.to_numpy(int),keys

def export(parts,cal,test,out,smoke=False):
    x=pd.concat([a for a,_,_ in parts],ignore_index=True)
    y=np.concatenate([b for _,b,_ in parts])
    a,b,_=cal
    z,t,keys=test
    if not x.columns.equals(a.columns) or not x.columns.equals(z.columns):
        raise ValueError('Feature mismatch')
    prep=make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler())
    train=prep.fit_transform(x)
    names=list(prep.get_feature_names_out())
    params=dict(iterations=320,depth=4,learning_rate=0.022954038321985136,
                l2_leaf_reg=3.564970730378141,random_strength=0.416559462504398,
                scale_pos_weight=1.5,random_seed=42,thread_count=2,verbose=False,
                allow_writing_files=False)
    print('Fitting CatBoost',flush=True)
    model=CatBoostClassifier(**params).fit(train,y)
    def scores(matrix):
        return model.predict(matrix,prediction_type='RawFormulaVal',thread_count=2)
    raw=scores(prep.transform(a))
    lr=LogisticRegression(C=1e6,max_iter=1000).fit(raw[:,None],b)
    slope=float(lr.coef_[0,0])
    intercept=float(lr.intercept_[0])
    if slope<=0:
        raise ValueError('Non-positive calibration slope')
    cuts=np.quantile(expit(slope*raw+intercept),np.arange(1,10)/10)
    values=prep.transform(z)
    logits=scores(values)
    prob=expit(logits*slope+intercept)
    baseline=expit(logits-np.log(params['scale_pos_weight']))
    k=len(t)//10
    metrics=dict(training_stays=len(y),calibration_stays=len(b),evaluation_stays=len(t),
                 auc=float(roc_auc_score(t,prob)),ap=float(average_precision_score(t,prob)),
                 brier_before=float(brier_score_loss(t,baseline)),brier_after=float(brier_score_loss(t,prob)),
                 predicted=float(prob.mean()),observed=float(t.mean()),
                 top_decile_lift=float(t[np.argsort(-prob)[:k]].mean()/t.mean()))
    version='fix30-'+uuid.uuid4().hex[:12]
    folder=out/version
    folder.mkdir(parents=True)
    model.save_model(str(folder/'model.cbm'))
    meta=dict(version=version,names=names,slope=slope,intercept=intercept,cuts=cuts.tolist(),
              params=params,smoke=smoke,source_features=x.columns.tolist(),
              medians=prep[0].statistics_.tolist(),indicators=prep[0].indicator_.features_.tolist(),
              mean=prep[1].mean_.tolist(),scale=prep[1].scale_.tolist())
    (folder/'metadata.json').write_text(json.dumps(meta,allow_nan=False,indent=2))
    features=pd.concat([keys,pd.DataFrame(values,columns=names)],axis=1)
    with duckdb.connect(str(folder/'features.duckdb')) as db:
        db.register('matrix',features)
        db.execute('CREATE TABLE features AS SELECT * FROM matrix')
        from compact import pack
        pack(db)
    from scoring import Predictor
    pred=Predictor(folder)
    try:
        for i in np.linspace(0,len(keys)-1,10,dtype=int):
            result=pred.predict(*keys.iloc[i])
            if abs(prob[i]-result['probability'])>1e-7:
                raise ValueError('Online/offline mismatch')
    finally:
        pred.close()
    (folder/'metrics.json').write_text(json.dumps(metrics,indent=2))
    (folder/'example.json').write_text(json.dumps(dict(beneficiary_id=keys.iloc[0,0],stay_id=keys.iloc[0,1])))
    temp=folder/'active.tmp'
    temp.write_text(version)
    temp.replace(out/'active.txt')
    print(json.dumps(metrics,indent=2))
    print('10/10 parity checks passed. Aggregate only:',folder/'metrics.json')

if __name__=='__main__':
    seen=set()
    parts=[read(i,seen) for i in (1,3,4,5,6)]
    cal=read(7,seen)
    test=read(2,seen)
    if sum(len(p[0]) for p in parts+[cal])!=222516 or len(test[0])!=38501:
        raise ValueError('Unexpected cohort size')
    export(parts,cal,test,OUT)
