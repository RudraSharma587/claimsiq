"""Offline calendar sensitivity and ensemble selection on synthetic claims."""
import argparse, hashlib, json
from pathlib import Path
from datetime import datetime
from importlib.metadata import version
from net import (torch, pd, np, duckdb, extract, people, sequence, neural, train,
                 prepare, save, CatBoostClassifier, PARAMS, score, DATA)
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.linear_model import LogisticRegression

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


def read(n,path,seen):
    print('Reading Sample',n,flush=True)
    with duckdb.connect(str(path),read_only=True) as con:
        con.execute('SET threads=4')
        members = people(con)
        if not members or None in members or seen.intersection(members):
            raise ValueError('Invalid or overlapping beneficiaries')
        seen.update(members)
        x,frame,_ = extract(con,n==1)
        if not set(frame.desynpuf_id)<=members:
            raise ValueError('Unknown beneficiary')
        d = con.execute('SELECT idx9,dis9 FROM anchors9 ORDER BY idx9').df()
        if not np.array_equal(d.idx9,np.arange(len(x))) or d.dis9.isna().any():
            raise ValueError('Date alignment')
        mo = pd.to_datetime(d.dis9).dt.strftime('%Y-%m').to_numpy()
        return (x,sequence(con,len(x)),frame.readmitted_30d.to_numpy(dtype=int),
                mo,frame.desynpuf_id.to_numpy())


def fit(a,q,y,b,s,device,root):
    root.mkdir(parents=True,exist_ok=True)
    path = root/'pair.npz'
    arrays = prepare(a,q,b,s)
    u,v,w,z = arrays
    if path.exists():
        with np.load(path,allow_pickle=False) as f:
            pair = f['pred']
        print('Reused CatBoost and hybrid GRU',flush=True)
    else:
        cat = CatBoostClassifier(**PARAMS).fit(u,y).predict_proba(w)[:,1]
        print('Hybrid GRU',flush=True)
        gru = neural((v,u),(z,w),y,device,[8],42,24)
        pair = np.column_stack([cat,gru])
        save(path,pred=pair)
    print('Attention GRU',flush=True)
    p,_,_ = train(arrays,y,device,(32,.15),root/'attention.npz',schedule=[.002]*9)
    pred = np.column_stack([pair,p])
    if pred.shape!=(len(b),3) or not np.isfinite(pred).all():
        raise ValueError('Prediction mismatch')
    return pred


def choose(y,p,mo):
    grid = []
    for i in range(6):
        for j in range(6-i):
            weights = [i/5,j/5,(5-i-j)/5]
            m = metrics(y,p@weights,mo)
            grid.append(dict(weights=weights,**m))
    # Prioritise same-month discrimination, then lift and overall AUC.
    floor = max(m['within_month_auc'] for m in grid)-.001
    best = max((m for m in grid if m['within_month_auc']>=floor),
               key=lambda m:(m['lift'],m['auc']))
    return best,grid


def logit(p):
    v = np.clip(p,1e-6,1-1e-6)
    return np.log(v/(1-v)).reshape(-1,1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu',action='store_true')
    parser.add_argument('--pooled-only',action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = 'cuda' if torch.cuda.is_available() and not args.cpu else 'cpu'
    paths = {1:DATA/'claims.duckdb',2:DATA/'fix16_sample2'/'sample2.duckdb'}
    paths.update({i:DATA/'fix17'/f'sample{i}'/f'sample{i}.duckdb' for i in range(3,8)})
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise SystemExit('Missing: '+str(missing))
    seen = set()
    z,s,t,tm,ids = read(2,paths[2],seen)
    parts = [read(i,paths[i],seen) for i in [1,3,4,5,6,7]]
    if any(not r[0].columns.equals(z.columns) for r in parts):
        raise ValueError('Feature mismatch')
    x = pd.concat([r[0] for r in parts],ignore_index=True)
    q,y,mo = [np.concatenate([r[i] for r in parts]) for i in (1,2,3)]
    validation = np.arange(len(y))>=len(y)-len(parts[-1][2])
    del parts
    if (len(y),len(t),int(t.sum()),len(set(ids)))!=(222516,38501,2590,27785):
        raise ValueError('Unexpected cohorts')
    versions = {k:version(k) for k in ['duckdb','scikit-learn','catboost','torch','numpy','pandas']}
    key = hashlib.sha256(str((versions,device)).encode())
    for f in sorted(Path(__file__).parent.glob('*.py')):
        key.update(f.read_bytes())
    for arr in (x.to_numpy(),q,y,mo.astype(str),validation,z.to_numpy(),s,tm.astype(str),ids.astype(str)):
        key.update(np.ascontiguousarray(arr).tobytes())
    work = DATA/'fix26'
    cache = work/'cache'/key.hexdigest()[:20]
    cache.mkdir(parents=True,exist_ok=True)
    output = work/datetime.now().strftime('summary_%Y%m%d_%H%M%S_%f.json')
    report = dict(device=device,versions=versions,weights_order=['catboost','hybrid','attention'],
                  validation_sample=7,evaluation_sample=2,experiments={})
    windows = [('pooled',np.ones(len(y),bool),np.ones(len(t),bool))]
    if not args.pooled_only:
        windows.extend([
            ('forward_2010',mo<='2009-11',(tm>='2010-01')&(tm<='2010-11')),
            ('forward_late_2010',mo<='2010-05',(tm>='2010-07')&(tm<='2010-11'))])
    for name,tr,te in windows:
        a,b = tr & ~validation,tr & validation
        target,months = t[te],tm[te]
        row = dict(training_stays=int(tr.sum()),validation_stays=int(b.sum()),
                   evaluation_stays=int(te.sum()),models={},selection={})
        report['experiments'][name] = row
        draws = {}
        for mode in ('static','combined'):
            print(name,mode,'development',flush=True)
            root = cache/name/mode
            X = design(x,mo,mode)
            Z = design(z,tm,mode)
            val = fit(X.loc[a],q[a],y[a],X.loc[b],q[b],device,root/'dev')
            best,grid = choose(y[b],val,mo[b])
            weights = best['weights']
            cal = LogisticRegression().fit(logit(val@weights),y[b])
            row['selection'][mode] = dict(best=best,grid=grid,
                intercept=float(cal.intercept_[0]),slope=float(cal.coef_[0,0]))
            print('Selected weights',weights,'Refitting',flush=True)
            pred = fit(X.loc[tr],q[tr],y[tr],Z.loc[te],s[te],device,root/'final')
            blend = pred@weights
            models = dict(catboost=pred[:,0],hybrid=pred[:,1],attention=pred[:,2],
                          equal20=(pred[:,0]+pred[:,1])/2,blend=blend,
                          calibrated=cal.predict_proba(logit(blend))[:,1])
            for tag,p in models.items():
                label = mode+'_'+tag
                m = metrics(target,p,months)
                m['monthly'] = {}
                for month in np.unique(months):
                    ix = months==month
                    m['monthly'][month] = dict(n=int(ix.sum()),observed=float(target[ix].mean()),
                                                predicted=float(p[ix].mean()))
                if tag in ('blend','catboost','equal20'):
                    vals = []
                    score(target,p,ids[te],bootstrap_out=vals)
                    draws[label] = np.asarray(vals)
                    m['delta_vs_static_cat'] = np.percentile(
                        draws[label]-draws['static_catboost'],[2.5,97.5]).tolist()
                    if tag=='blend' and mode=='combined':
                        m['delta_vs_static_blend'] = np.percentile(
                            draws[label]-draws['static_blend'],[2.5,97.5]).tolist()
                row['models'][label] = m
                print(f"{label} AUC {m['auc']:.6f} | within {m['within_month_auc']:.6f} | lift {m['lift']:.4f} | Brier {m['brier']:.6f}",flush=True)
            tmp = output.with_suffix('.tmp')
            tmp.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
            tmp.replace(output)
            print('Checkpoint',output,flush=True)
    print('Share aggregate only:',output)


if __name__=='__main__':
    main()
