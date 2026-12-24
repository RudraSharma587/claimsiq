"""Run from ClaimsIQ root using python validation/run_fix15.py. No API calls."""
import sys, json, hashlib
from pathlib import Path
from datetime import datetime, timezone
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bench15 import repeat,render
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

def main():
    if not DB_PATH.exists(): sys.exit("Missing original data/claims.duckdb")
    with duckdb.connect(str(DB_PATH),read_only=True) as con:
        stays=t.load_stays(con)
        parts=t.split_by_beneficiary(stays)
        if list(map(len,parts))!=[23001,7743,7743]:sys.exit('Cohort changed. Check source and split.')
        df=prepare(stays,*parts)
        extra,audit=add_history(con,df)
    if audit != dict(overlapping_next=458,same_day_next=68,overlapping_previous=467,invalid_duration=0) or int(df.readmitted_30d.sum())!=1941:
        raise ValueError('Development cohort differs from Fix 10')
    print('Development label audit',audit)
    base=list(t.FEATURE_SETS['numeric_32'])
    report=repeat(pd.concat([df,extra],axis=1),dict(baseline=base,numeric=base+list(extra),categorical=[]))
    report['audit']=audit
    report['source_sha256']=hashlib.sha256(Path(t.__file__).read_bytes()).hexdigest()
    from importlib.metadata import version
    report['versions']={p:version(p) for p in ['scikit-learn','duckdb','pandas','numpy','xgboost','catboost']}
    report["reference_matches"]=abs(report["summary"]["fixed"]["auc"]-.63810)<.00001
    if not report['reference_matches']:print('WARNING: reference changed. Check dependencies and cohort.')
    out=Path(__file__).parent/('development_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')+'.json')
    with out.open('x') as f: json.dump(report,f,indent=2)
    out.with_suffix(".html").write_text(render(report),encoding="utf8")
    print('Share this aggregate file:',out)
if __name__=='__main__':main()
