"""ClaimsIQ Fix 23. Read-only diagnostics. No training."""
from pathlib import Path
import sys, hashlib, argparse, json
from datetime import datetime
from importlib.metadata import version
ENGINE = Path(__file__).resolve().parent
sys.path.insert(0,str(ENGINE))
import run_fix21 as old
import cohort20
import duckdb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

DATA = ENGINE.parents[1]/'data'


def inspect_stays(con):
    frame = cohort20.load_stays(con)
    con.register('keys23',frame[['desynpuf_id','clm_id']].assign(idx=np.arange(len(frame))))
    con.execute("""
        CREATE TEMP TABLE ip23 AS
        SELECT desynpuf_id,clm_id,min(coalesce(clm_admsn_dt,clm_from_dt)) adm,
          max(coalesce(nch_bene_dschrg_dt,clm_thru_dt)) dis,
          left(arg_min(icd9_dgns_cd_1,segment),3) dx
        FROM inpatient_claims GROUP BY 1,2
    """)
    rows = con.execute("""
        WITH seq AS (
          SELECT *,lead(adm) OVER w AS next_adm,lead(dx) OVER w AS next_dx,
                 max(dis) OVER (PARTITION BY desynpuf_id ORDER BY adm,clm_id
                     ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS prior_end
          FROM ip23 WINDOW w AS (PARTITION BY desynpuf_id ORDER BY adm,clm_id)
        ), anchors AS (
          SELECT s.*,k.idx FROM seq s JOIN keys23 k USING(desynpuf_id,clm_id)
        ), alternatives AS (
          SELECT a.idx, countif(b.adm=a.dis)>0 AS same_day,
                 countif(b.adm>a.dis)>0 AS later
          FROM anchors a LEFT JOIN ip23 b ON a.desynpuf_id=b.desynpuf_id
           AND b.clm_id<>a.clm_id AND b.adm BETWEEN a.dis AND a.dis+30
           AND (b.adm>a.adm OR (b.adm=a.adm AND b.clm_id>a.clm_id))
          GROUP BY a.idx
        ), deaths AS (
          SELECT desynpuf_id,min(bene_death_dt) death FROM beneficiary_summary GROUP BY 1
        )
        SELECT a.idx,year(a.dis) AS yr,a.dx,a.next_dx,a.next_adm-a.dis AS gap,
            coalesce(a.prior_end>a.adm,false) AS prior_overlap,
            coalesce(death BETWEEN a.dis AND a.dis+30,false) AS death30,
            coalesce(death<a.dis,false) AS death_before_discharge,
            same_day,later
        FROM anchors a JOIN alternatives USING(idx) LEFT JOIN deaths USING(desynpuf_id)
        ORDER BY a.idx
    """).df()
    y = frame.readmitted_30d.to_numpy(dtype=int)
    if (len(y),int(y.sum()),frame.desynpuf_id.nunique()) != (38501,2590,27785):
        raise ValueError('Wrong Sample 2 cohort')
    if not np.array_equal(rows.idx,np.arange(len(y))) or not np.array_equal(
            rows.gap.between(0,30).fillna(False).to_numpy(dtype=bool, na_value=False), y):
        raise ValueError('Label reconstruction mismatch')
    return frame,rows,y


def stability(con):
    flags = cohort20.CHRONIC_FLAGS
    cols = ','.join(f'a.{f} AS prev_{f},b.{f} AS curr_{f}' for f in flags)
    df = con.execute(f"""SELECT a.year AS yr,{cols},
            a.medreimb_car AS old_cost,b.medreimb_car AS new_cost
        FROM beneficiary_summary a JOIN beneficiary_summary b
        ON a.desynpuf_id=b.desynpuf_id AND b.year=a.year+1""").df()
    result = {}
    for year,d in df.groupby('yr'):
        item = dict(pairs=len(d),conditions={})
        corr = d.old_cost.rank().corr(d.new_cost.rank())
        item['carrier_spend_rank_corr'] = float(corr) if pd.notna(corr) else None
        for f in flags:
            pair = d[['prev_'+f,'curr_'+f]].dropna().astype(int)
            a,b = pair.iloc[:,0],pair.iloc[:,1]
            item['conditions'][f] = {
                str(i):dict(n=int((a==i).sum()),next_year_rate=float(b[a==i].mean())
                            if (a==i).any() else None) for i in (0,1)}
        result[str(year)] = item
    return result


def recurrence(rows):
    valid = rows.dx.str.fullmatch('[0-9]{3}|V[0-9]{2}',na=False) & rows.next_dx.str.fullmatch('[0-9]{3}|V[0-9]{2}',na=False)
    result = {}
    for name,mask in [('0_30',rows.gap.between(0,30)),('31_365',rows.gap.between(31,365))]:
        d = rows[valid & mask]
        if len(d):
            expected = d.dx.value_counts(normalize=True).mul(
                d.next_dx.value_counts(normalize=True),fill_value=0).sum()
            result[name] = dict(pairs=len(d),same_prefix=float((d.dx==d.next_dx).mean()),
                                independent_match=float(expected))
    return result


def cached():
    load,torch = old.load,old.torch
    args = argparse.Namespace(full=True,cpu=True,sample2=DATA/'fix16_sample2'/'sample2.duckdb')
    paths = {1: DATA/'claims.duckdb', 2: args.sample2}
    if args.full:
        paths.update({i: DATA/'fix17'/f'sample{i}'/f'sample{i}.duckdb' for i in range(3,8)})
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise SystemExit('Missing local databases:\n'+'\n'.join(missing))
    torch.set_num_threads(4)
    device = 'cuda' if torch.cuda.is_available() and not args.cpu else 'cpu'
    print('Device:',device,flush=True)
    seen = set()
    z, s, labels, ids = load(paths[2],2,seen)
    if (len(z),len(set(ids)),int(labels.sum())) != (38501,27785,2590):
        raise ValueError('Sample 2 cohort differs from Fix 16')
    samples = [n for n in paths if n!=2]
    parts = [load(paths[n],n,seen) for n in samples]
    if any(not p[0].columns.equals(z.columns) for p in parts):
        raise ValueError('Feature mismatch')
    x = pd.concat([p[0] for p in parts],ignore_index=True)
    q = np.concatenate([p[1] for p in parts])
    y = np.concatenate([p[2] for p in parts])
    groups = np.concatenate([p[3] for p in parts])
    del parts
    if len(y) != (222516 if args.full else 30744):
        raise ValueError('Unexpected training size')
    versions = {k:version(k) for k in ['duckdb','scikit-learn','catboost','numpy','pandas','torch']}
    key = hashlib.sha256(str((device,versions,samples)).encode())
    for file in sorted(ENGINE.glob('*.py')):
        key.update(file.read_bytes())
    for arr in (x.to_numpy(),q,y,z.to_numpy(),s,groups.astype(str),ids.astype(str)):
        key.update(np.ascontiguousarray(arr).tobytes())
    work = DATA/'fix21'
    cache = work/'cache'/key.hexdigest()[:20]
    path = cache/'full_4_10_10.npz'
    if not path.exists():
        print('No exact Fix 21 cache match. Reporting cohort diagnostics only.')
        return labels,ids,{}
    with np.load(path,allow_pickle=False) as saved:
        p = saved['pred']
    if p.shape!=(38501,5) or not np.isfinite(p).all() or p.min()<0 or p.max()>1:
        raise ValueError('Invalid prediction cache')
    return labels,ids,dict(catboost=p[:,0],fix20_equal=(p[:,0]+p[:,2])/2,
                           fix21_weighted=.4*p[:,0]+.6*p[:,[1,3,4]].mean(axis=1))


def summary(y,models,mask):
    ix = np.asarray(mask,dtype=bool)
    t = y[ix]
    result = dict(stays=len(t),positives=int(t.sum()),rate=float(t.mean()) if len(t) else None)
    if len(t)<100 or min(t.sum(),len(t)-t.sum())<20:
        return result
    for name,p in models.items():
        v = p[ix]
        k = len(t)//10
        hits = int(t[np.argsort(v,kind='stable')[-k:]].sum())
        result[name] = dict(auc=float(roc_auc_score(t,v)),ap=float(average_precision_score(t,v)),
                            hits=hits,lift=float(hits/k/t.mean()),mean_prediction=float(v.mean()),
                            brier=float(np.mean((v-t)**2)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-only',action='store_true')
    args = parser.parse_args()
    path = DATA/'fix16_sample2'/'sample2.duckdb'
    print('Auditing Sample 2...',flush=True)
    with duckdb.connect(str(path),read_only=True) as con:
        con.execute('SET threads=4')
        frame,rows,y = inspect_stays(con)
        annual = stability(con)
    same = rows.same_day.to_numpy(dtype=bool, na_value=False)
    later = rows.later.to_numpy(dtype=bool, na_value=False)
    overlap = rows.gap.lt(0).fillna(False).to_numpy(dtype=bool, na_value=False)
    all_rows = np.ones(len(y),dtype=bool)
    masks = {'all':all_rows,'age_under_65':frame.age<65,'age_65_79':frame.age.between(65,79),
             'age_80_plus':frame.age>=80,'prior_admission':frame.prior_admissions_365d>0,
             'no_prior_admission':frame.prior_admissions_365d==0,
             'chronic_0_2':frame.chronic_count<=2,'chronic_3_5':frame.chronic_count.between(3,5),
             'chronic_6_plus':frame.chronic_count>=6,'year_2009':rows.yr==2009,'year_2010':rows.yr==2010,
             'exclude_overlap':~overlap & ~rows.prior_overlap.to_numpy(dtype=bool, na_value=False),
             'exclude_death_flags':~(rows.death30 | rows.death_before_discharge).to_numpy(dtype=bool, na_value=False)}
    report = dict(sample=2,annual=annual,diagnosis=recurrence(rows),
                  audit=dict(next_overlap=int(overlap.sum()),prior_overlap=int(rows.prior_overlap.sum()),
                             same_day=int(same.sum()),death30=int(rows.death30.sum()),
                             death_before_discharge=int(rows.death_before_discharge.sum())))
    folder = DATA/'fix23'
    folder.mkdir(parents=True,exist_ok=True)
    out = folder/datetime.now().strftime('summary_%Y%m%d_%H%M%S.json')
    def write(models):
        report['models'] = list(models)
        report['groups'] = {k:summary(y,models,m) for k,m in masks.items()}
        report['labels'] = {}
        for name,target in [('original',y),('any_0_30',same|later),('any_1_30',later)]:
            stats = summary(target.astype(int),models,all_rows)
            stats.update(gained=int(((target==1)&(y==0)).sum()),lost=int(((target==0)&(y==1)).sum()))
            report['labels'][name] = stats
        temp = out.with_suffix('.tmp')
        temp.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
        temp.replace(out)
    write({})
    print('Initial aggregate saved:',out,flush=True)
    if not args.audit_only and any((DATA/'fix21'/'cache').glob('*/full_4_10_10.npz')):
        labels,ids,models = cached()
        if not np.array_equal(labels,y) or not np.array_equal(ids,frame.desynpuf_id):
            raise ValueError('Evaluation ordering changed')
        write(models)
    for name,row in report['labels'].items():
        print(name,'positives',row['positives'],'gained',row['gained'],'lost',row['lost'])
        for model in report['models']:
            m = row[model]
            print(f"  {model}: AUC {m['auc']:.6f} | lift {m['lift']:.4f} | hits {m['hits']}")
    if not report['models']:
        print('Audit only. No model metrics included.')
    print('Share aggregate only:',out)


if __name__=='__main__':
    main()
