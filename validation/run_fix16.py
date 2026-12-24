"""Run from ClaimsIQ root using python validation/run_fix16.py. No API calls."""
import sys, json, hashlib
from pathlib import Path
from datetime import datetime, timezone
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from metrics16 import PARAMS, score, check
import duckdb
from scripts import train_readmission as t
from app.db import DB_PATH

def prepare(stays,train,valid,test):
    import pandas as pd
    allowed=set(stays.iloc[train].desynpuf_id)
    others=set(stays.iloc[valid].desynpuf_id)
    if allowed & others or (allowed|others)&set(stays.iloc[test].desynpuf_id):
        raise ValueError("Overlapping beneficiaries")
    df=pd.concat([stays.iloc[train].assign(split='train'),
                  stays.iloc[valid].assign(split='validation')],ignore_index=True)
    for col in t.CATEGORICAL:
        df[col]=df[col].astype('string').fillna('missing').astype(str)
    return df

from recent import aggregate
import pandas as pd

def add_history(con,df):
    keys=df[['desynpuf_id','clm_id']].copy()
    keys['idx9']=range(len(keys))
    con.register('dev_keys9',keys)
    con.execute("""CREATE TEMP TABLE stays9 AS
        SELECT desynpuf_id,clm_id,min(coalesce(clm_admsn_dt,clm_from_dt)) AS adm9,
        max(coalesce(nch_bene_dschrg_dt,clm_thru_dt)) AS dis9
        FROM inpatient_claims GROUP BY 1,2""")
    idx=con.execute("""SELECT k.*,s.adm9,s.dis9 FROM dev_keys9 k JOIN stays9 s
        USING (desynpuf_id,clm_id) ORDER BY idx9""").df()
    if len(idx)!=len(df) or idx[['adm9','dis9']].isna().any().any():
        raise ValueError('Missing admission/discharge or key mismatch')
    con.register('anchors9',idx)
    seq=con.execute("""WITH seq AS (
       SELECT *, lead(adm9) OVER w AS following,lag(dis9) OVER w AS preceding
       FROM stays9 WINDOW w AS (PARTITION BY desynpuf_id ORDER BY adm9,clm_id))
       SELECT count(*) FILTER(WHERE following < s.dis9),
       count(*) FILTER(WHERE following = s.dis9),
       count(*) FILTER(WHERE preceding > s.adm9),
       count(*) FILTER(WHERE s.dis9 < s.adm9)
       FROM seq s JOIN dev_keys9 USING(desynpuf_id,clm_id)""").fetchone()
    audit=dict(zip(['overlapping_next','same_day_next','overlapping_previous','invalid_duration'],seq))
    extra=[]
    for prefix,table,date in [('ip','stays9','dis9'),('op','outpatient_claims','clm_from_dt'),
                              ('carrier','carrier_claims','clm_from_dt'),('rx','prescription_drug_events','srvc_dt')]:
        print('Summarising',table,flush=True)
        exclude='AND c.clm_id <> a.clm_id AND c.adm9 <= c.dis9' if prefix=='ip' else ''
        events=con.execute(f"""SELECT a.idx9,datediff('day',c.{date},a.adm9) AS gap9,
             count(*) AS freq9 FROM anchors9 a JOIN {table} c
             ON a.desynpuf_id=c.desynpuf_id AND c.{date}<a.adm9
             AND c.{date}>=a.adm9 - INTERVAL 365 DAYS {exclude} GROUP BY 1,2""").df()
        extra.append(aggregate(events,len(df),prefix))
    return pd.concat(extra,axis=1),audit

from scripts import build_db as loader
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from catboost import CatBoostClassifier
from importlib.metadata import version
HERE=Path(__file__).resolve().parent
DATA=ROOT/'data'/'fix16_sample2'
DB2=DATA/'sample2.duckdb'
OUT=HERE/'sample2_results.json'

def build():
    if DB2.exists(): return
    loader.SOURCES={table:[url.replace('Sample_1','Sample_2').replace('sample_1','sample_2') for url in urls]
                    for table,urls in loader.SOURCES.items()}
    loader.SOURCES['beneficiary_summary']=[loader.PUF+f'de1_0_{year}_beneficiary_summary_file_sample_2.zip' for year in (2008,2009,2010)]
    raw=DATA/'raw'
    print('Downloading eight CMS Sample 2 archives to',raw,flush=True)
    errors=loader.download(raw)
    if errors:sys.exit(str(errors))
    print(loader.load(raw,DB2))

def people(con):
    return {r[0] for r in con.execute('SELECT DISTINCT desynpuf_id FROM beneficiary_summary').fetchall()}

def extract(con,dev):
    frame=t.load_stays(con)
    if dev:
        parts=t.split_by_beneficiary(frame)
        if list(map(len,parts))!=[23001,7743,7743]:raise ValueError('Source cohort changed')
        frame=prepare(frame,*parts)
        if int(frame.readmitted_30d.sum())!=1941:raise ValueError('Development labels changed')
    else:
        frame=frame.reset_index(drop=True)
    extra,audit=add_history(con,frame)
    df=pd.concat([frame,extra],axis=1)
    base=list(t.FEATURE_SETS['numeric_32'])
    names=[c for c in base+list(extra) if c!='stay_paid']
    if len(names)!=51 or df.duplicated(['desynpuf_id','clm_id']).any(): raise ValueError('Schema mismatch')
    return df[names].astype(float).replace([float('inf'),-float('inf')],float('nan')),df,audit

def main():
    if OUT.exists(): sys.exit('Existing result preserved: '+str(OUT))
    if not DB_PATH.exists() or DB_PATH.resolve()==DB2.resolve():sys.exit('Check original data/claims.duckdb')
    build()
    with duckdb.connect(str(DB_PATH),read_only=True) as con:
        ids=people(con)
        x,dev,audit=extract(con,True)
    prep=make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler())
    model=CatBoostClassifier(**PARAMS)
    model.fit(prep.fit_transform(x),dev.readmitted_30d.astype(int).to_numpy())
    with duckdb.connect(str(DB2),read_only=True) as con:
        other=people(con)
        if not ids or not other or None in ids|other or ids & other:raise ValueError('Missing or overlapping beneficiary IDs')
        z,test,audit2=extract(con,False)
    if not x.columns.equals(z.columns) or not set(test.desynpuf_id)<=other:raise ValueError('Sample mismatch')
    p=model.predict_proba(prep.transform(z))[:,1]
    report=score(test.readmitted_30d,p,test.desynpuf_id)
    report.update(sample=2,overlap=0,development_stays=len(x),params=PARAMS,features=list(x.columns),
                  audit_train=audit,audit_sample2=audit2,versions={k:version(k) for k in ('duckdb','catboost','scikit-learn','pandas','numpy')})
    body=json.dumps(report,indent=2,allow_nan=False)
    with OUT.open('x') as f:f.write(body)
    print(body,'\nShare:',OUT)
if __name__=='__main__': main()
