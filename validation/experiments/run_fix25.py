"""ClaimsIQ 25. Local synthetic temporal diagnostics, aggregate outputs only."""
import argparse
from datetime import datetime
from pathlib import Path
import json
from importlib.metadata import version
from metrics16 import PARAMS
from base20 import extract, people
import duckdb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score

DATA = Path(__file__).resolve().parents[2]/'data'
MONTHS = [f'{y}-{m:02d}' for y in (2009,2010) for m in range(1,13)]


def coverage(con):
    # Annual coverage fields are retrospective audit filters, never predictors.
    con.execute("""CREATE TEMP TABLE enroll25 AS
        SELECT desynpuf_id, year AS yr,
            coalesce(bene_hi_cvrage_tot_mons=12 AND bene_smi_cvrage_tot_mons=12
                AND bene_hmo_cvrage_tot_mons=0,false) AS full_year
        FROM beneficiary_summary WHERE year IN (2009,2010)""")
    con.execute("""CREATE TEMP TABLE stable25 AS
        SELECT desynpuf_id FROM enroll25 GROUP BY 1
        HAVING count(distinct yr)=2 AND bool_and(full_year)""")
    annual = {}
    for yr,n,full in con.execute("""SELECT yr,count(distinct desynpuf_id),
        count(distinct desynpuf_id) FILTER(WHERE full_year) FROM enroll25 GROUP BY yr""").fetchall():
        annual[str(yr)] = dict(people=n,full_year=full)
    stable = con.execute('SELECT count(*) FROM stable25').fetchone()[0]
    monthly = {m:{} for m in MONTHS}
    streams = [('ip','stays9','adm9'),('op','outpatient_claims','clm_from_dt'),
               ('carrier','carrier_claims','clm_from_dt'),('rx','prescription_drug_events','srvc_dt')]
    con.execute('CREATE TEMP TABLE active25(desynpuf_id VARCHAR, mo VARCHAR)')
    for name,table,date in streams:
        print('Monthly counts:',name,flush=True)
        con.execute(f"""CREATE OR REPLACE TEMP TABLE counts25 AS
            SELECT desynpuf_id,strftime({date},'%Y-%m') AS mo,count(*) AS n
            FROM {table} WHERE {date} BETWEEN DATE '2009-01-01' AND DATE '2010-12-31'
            GROUP BY 1,2""")
        con.execute('INSERT INTO active25 SELECT desynpuf_id,mo FROM counts25')
        for mo,n,users,fixed,events in con.execute("""
            SELECT mo,sum(n),count(*),count(s.desynpuf_id),
                   coalesce(sum(n) FILTER(WHERE s.desynpuf_id IS NOT NULL),0)
            FROM counts25 c LEFT JOIN stable25 s USING(desynpuf_id) GROUP BY mo""").fetchall():
            monthly[mo][name] = dict(events=n,active=users,stable_active=fixed,stable_events=events)
    for mo,n,fixed in con.execute("""SELECT mo,count(distinct a.desynpuf_id),
        count(distinct s.desynpuf_id) FROM active25 a LEFT JOIN stable25 s USING(desynpuf_id)
        GROUP BY mo""").fetchall():
        monthly[mo].update(active_any=n,stable_active_any=fixed)
    return dict(annual=annual,stable_people=stable,monthly=monthly)


def read(n,path,seen):
    print('Reading sample',n,flush=True)
    with duckdb.connect(str(path),read_only=True) as con:
        con.execute('SET threads=4')
        members = people(con)
        if not members or None in members or seen.intersection(members):
            raise ValueError('Missing or overlapping beneficiary IDs')
        seen.update(members)
        x,frame,_ = extract(con,n==1)
        if not set(frame.desynpuf_id)<=members:
            raise ValueError('Unknown beneficiaries')
        dates = con.execute('SELECT idx9,dis9 FROM anchors9 ORDER BY idx9').df()
        if not np.array_equal(dates.idx9,np.arange(len(x))) or dates.dis9.isna().any():
            raise ValueError('Invalid date alignment')
        mo = pd.to_datetime(dates.dis9).dt.strftime('%Y-%m').to_numpy()
        y = frame.readmitted_30d.to_numpy(dtype=int)
        if n==2:
            if (len(x),int(y.sum()),frame.desynpuf_id.nunique())!=(38501,2590,27785):
                raise ValueError('Unexpected Sample 2 cohort')
            audit = coverage(con)
            stable = con.execute("""SELECT s.desynpuf_id IS NOT NULL AS covered
                FROM anchors9 a LEFT JOIN stable25 s USING(desynpuf_id) ORDER BY a.idx9""").fetchnumpy()['covered']
            return x,y,mo,audit,np.asarray(stable,dtype=bool)
        return x,y,mo


def metrics(y,p,mo):
    out = dict(stays=len(y),positives=int(y.sum()))
    if not len(y):
        return out
    out.update(observed=float(y.mean()),predicted=float(p.mean()),brier=float(np.mean((y-p)**2)))
    if len(np.unique(y))!=2 or len(y)<10:
        return out
    out.update(auc=float(roc_auc_score(y,p)),ap=float(average_precision_score(y,p)))
    k = len(y)//10
    cutoff = np.partition(p,len(y)-k)[len(y)-k]
    hi,tie = p>cutoff,p==cutoff
    hits = float(y[hi].sum()+(k-hi.sum())*y[tie].mean())
    out.update(expected_hits=hits,lift=hits/k/float(y.mean()))
    total = weighted = 0
    for m in np.unique(mo):
        mask = mo==m
        pos = int(y[mask].sum())
        pairs = pos*(int(mask.sum())-pos)
        if pairs:
            weighted += pairs*float(roc_auc_score(y[mask],p[mask]))
            total += pairs
    out['within_month_auc'] = weighted/total if total else None
    return out


def design(x,mo,mode):
    idx = np.array([(int(m[:4])-2009)*12+int(m[5:])-1 for m in mo])
    dates = pd.DataFrame(dict(elapsed_month=idx,month_in_year=idx%12+1))
    if mode=='calendar':
        return dates
    if mode=='static':
        return x
    return pd.concat([x.reset_index(drop=True),dates],axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full',action='store_true')
    parser.add_argument('--audit-only',action='store_true')
    args = parser.parse_args()
    paths = {2:DATA/'fix16_sample2'/'sample2.duckdb'}
    if not args.audit_only:
        paths[1] = DATA/'claims.duckdb'
        if args.full:
            paths.update({i:DATA/'fix17'/f'sample{i}'/f'sample{i}.duckdb' for i in range(3,8)})
    for path in paths.values():
        if not path.is_file():
            raise SystemExit(f'Missing {path}')
    seen = set()
    z,t,months,audit,stable = read(2,paths[2],seen)
    report = dict(sample=2,coverage=audit,experiments={},params=PARAMS,
                  versions={k:version(k) for k in ['duckdb','catboost','scikit-learn','pandas','numpy']})
    folder = DATA/'fix25'
    folder.mkdir(parents=True,exist_ok=True)
    out = folder/datetime.now().strftime('summary_%Y%m%d_%H%M%S_%f.json')
    def save():
        tmp = out.with_suffix('.tmp')
        tmp.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
        tmp.replace(out)
    print('Annual enrolment',audit['annual'],'Stable cohort',audit['stable_people'])
    print('Month   Active-any   IP starts   OP rows   Carrier rows   RX rows   Stable IP starts')
    for m,row in audit['monthly'].items():
        mask = months==m
        row.update(stays=int(mask.sum()),positives=int(t[mask].sum()),
                   stable_stays=int((mask&stable).sum()),stable_positives=int(t[mask&stable].sum()))
        print(m,row.get('active_any',0),*[row.get(k,{}).get('events',0) for k in ('ip','op','carrier','rx')],
              row.get('ip',{}).get('stable_events',0))
    save()
    print('Aggregate file:',out,flush=True)
    if args.audit_only:
        return
    samples = [i for i in paths if i!=2]
    parts = [read(i,paths[i],seen) for i in samples]
    if any(not b[0].columns.equals(z.columns) for b in parts):
        raise ValueError('Feature mismatch')
    x = pd.concat([b[0] for b in parts],ignore_index=True)
    y = np.concatenate([b[1] for b in parts])
    mo = np.concatenate([b[2] for b in parts])
    del parts
    if len(y)!=(222516 if args.full else 30744):
        raise ValueError('Training cohort changed')
    report['training_samples'] = samples
    y09 = (months>='2009-01') & (months<='2009-11')
    y10 = (months>='2010-01') & (months<='2010-11')
    all_rows = np.ones(len(t),dtype=bool)
    # November 30 plus 30 days ends before January 1.
    for split,train,tests in [
        ('pooled',np.ones(len(y),dtype=bool),{'all':all_rows,'stable':stable,'2009':y09,'2010':y10,
            'stable_2009':stable&y09,'stable_2010':stable&y10}),
        ('early_only',(mo>='2009-01')&(mo<='2009-11'),{'2009':y09,'forward_2010':y10,
            'forward_stable':y10&stable})]:
        for mode in ('static','calendar','combined'):
            print('Fitting',split,mode,flush=True)
            a = design(x.loc[train],mo[train],mode)
            b = design(z,months,mode)
            prep = make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler())
            model = CatBoostClassifier(**PARAMS).fit(prep.fit_transform(a),y[train])
            prob = model.predict_proba(prep.transform(b))[:,1]
            result = dict(training_stays=int(train.sum()),training_rate=float(y[train].mean()),scores={})
            report['experiments'][split+'_'+mode] = result
            for label,mask in tests.items():
                r = metrics(t[mask],prob[mask],months[mask])
                result['scores'][label] = r
                if 'auc' in r:
                    print(f"  {label} AUC {r['auc']:.5f} | within {r['within_month_auc']} | lift {r['lift']:.3f} | observed {r['observed']:.4f} | predicted {r['predicted']:.4f}")
            save()
    print('Share aggregate only:',out)


if __name__=='__main__':
    main()
