"""ClaimsIQ 27. Local synthetic temporal diagnostics, aggregate outputs only."""
import argparse
from datetime import datetime
from pathlib import Path
import json
from importlib.metadata import version
from metrics16 import PARAMS, score
import hashlib
import optuna
from sklearn.model_selection import StratifiedGroupKFold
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
        return x,y,mo,frame.desynpuf_id.to_numpy()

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



def transform(a,b):
    prep = make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler())
    return prep.fit_transform(a),prep.transform(b)


def predict(a,y,b,params,seed,folder):
    key = hashlib.sha256(json.dumps([params,seed],sort_keys=True).encode()).hexdigest()[:24]
    folder.mkdir(parents=True,exist_ok=True)
    file = folder/(key+'.npy')
    if file.exists():
        p = np.load(file,allow_pickle=False)
    else:
        options = dict(PARAMS,**params)
        options['random_seed'] = seed
        model = CatBoostClassifier(**options).fit(a,y)
        p = model.predict_proba(b)[:,1]
        # Invert the class-weight odds multiplier before mixing probabilities.
        w = params.get('scale_pos_weight',1.)
        p = p/(p+w*(1-p))
        tmp = file.with_suffix('.tmp')
        with tmp.open('wb') as f:
            np.save(f,p,allow_pickle=False)
        tmp.replace(file)
    if p.shape!=(len(b),) or not np.isfinite(p).all():
        raise ValueError('Invalid prediction cache: '+str(file))
    return p


def search(x,y,mo,ids,root,count):
    folds = []
    cv = StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=42)
    for i,(tr,va) in enumerate(cv.split(x,y,ids)):
        if set(ids[tr]) & set(ids[va]):
            raise ValueError('Fold overlap')
        a,b = transform(x.iloc[tr],x.iloc[va])
        folds.append((a,y[tr],b,va,root/f'fold{i}'))

    def oof(params,seed):
        p = np.full(len(y),np.nan)
        for a,target,b,ix,folder in folds:
            p[ix] = predict(a,target,b,params,seed,folder)
        return p

    sampler = optuna.samplers.TPESampler(seed=27,n_startup_trials=5)
    study = optuna.create_study(directions=['maximize']*3,sampler=sampler)
    history = []
    candidates = []
    for i in range(count+1):
        if i==0:
            params = {}
        else:
            trial = study.ask()
            params = dict(depth=trial.suggest_int('depth',3,7),
                iterations=trial.suggest_int('iterations',120,360,step=40),
                learning_rate=trial.suggest_float('learning_rate',.018,.09,log=True),
                l2_leaf_reg=trial.suggest_float('l2_leaf_reg',2.,60.,log=True),
                random_strength=trial.suggest_float('random_strength',.1,4.),
                scale_pos_weight=trial.suggest_categorical('scale_pos_weight',[1.,1.5,3.]))
        m = metrics(y,oof(params,42),mo)
        if i:
            study.tell(trial,[m['auc'],m['within_month_auc'],m['lift']])
        history.append(dict(index=i,params=params,**m))
        print(f"Candidate {i}/{count} | AUC {m['auc']:.5f} | within {m['within_month_auc']:.5f} | lift {m['lift']:.3f}",flush=True)
    goals = ('auc','within_month_auc','lift')
    shortlist = sorted({0,*[max(history,key=lambda m:m[k])['index'] for k in goals]})
    for idx in shortlist:
        print('Seed averaging candidate',idx,flush=True)
        pred = np.mean([oof(history[idx]['params'],seed) for seed in (42,137,251)],axis=0)
        candidates.append((idx,pred))
    blends = []
    for pos,(i,p) in enumerate(candidates):
        blends.append(dict(indices=[i],**metrics(y,p,mo)))
        for j,q in candidates[:pos]:
            blends.append(dict(indices=[j,i],**metrics(y,(p+q)/2,mo)))
    winners = {k:max(blends,key=lambda m:(m[k],m['auc']))['indices'] for k in goals}
    print('Locked selections:',winners,flush=True)
    return dict(trials=history,seed_averaged=blends,selections=winners)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trials',type=int,default=10)
    parser.add_argument('--pooled-only',action='store_true')
    args = parser.parse_args()
    if args.trials<1:
        parser.error('Use at least one trial')
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    paths = {1:DATA/'claims.duckdb',2:DATA/'fix16_sample2'/'sample2.duckdb'}
    paths.update({i:DATA/'fix17'/f'sample{i}'/f'sample{i}.duckdb' for i in range(3,8)})
    for path in paths.values():
        if not path.is_file():
            raise SystemExit('Missing '+str(path))
    seen = set()
    z,t,tm,tid = read(2,paths[2],seen)
    parts = [read(n,paths[n],seen) for n in (1,3,4,5,6,7)]
    if any(not p[0].columns.equals(z.columns) for p in parts):
        raise ValueError('Inconsistent feature sets')
    x = pd.concat([p[0] for p in parts],ignore_index=True)
    y,mo,ids = [np.concatenate([p[i] for p in parts]) for i in (1,2,3)]
    del parts
    if (len(y),len(t),int(t.sum()),len(set(tid)))!=(222516,38501,2590,27785):
        raise ValueError('Changed cohort')
    versions = {k:version(k) for k in ('duckdb','catboost','scikit-learn','numpy','pandas','optuna')}
    key = hashlib.sha256(str(versions).encode())
    for f in sorted(Path(__file__).parent.glob('*.py')):
        key.update(f.read_bytes())
    for data in (x.to_numpy(),y,mo.astype(str),ids.astype(str),z.to_numpy(),tm.astype(str),tid.astype(str)):
        key.update(np.ascontiguousarray(data).tobytes())
    work = DATA/'fix27'
    work.mkdir(parents=True,exist_ok=True)
    cache = work/'cache'/key.hexdigest()[:20]
    out = work/datetime.now().strftime('summary_%Y%m%d_%H%M%S_%f.json')
    report = dict(evaluation_sample=2,versions=versions,base_params=PARAMS,seeds=[42,137,251],experiments={})
    windows = [('pooled',np.ones(len(y),bool),np.ones(len(t),bool))]
    if not args.pooled_only:
        windows += [('forward_2010',mo<='2009-11',(tm>='2010-01')&(tm<='2010-11')),
                    ('forward_late_2010',mo<='2010-05',(tm>='2010-07')&(tm<='2010-11'))]
    for name,tr,te in windows:
        print('Window',name,'training stays',int(tr.sum()),flush=True)
        root = cache/name
        target,months = t[te],tm[te]
        X = design(x.loc[tr],mo[tr],'combined')
        Z = design(z.loc[te],months,'combined')
        row = search(X,y[tr],mo[tr],ids[tr],root,args.trials)
        row.update(training_stays=int(tr.sum()),results={})
        report['experiments'][name] = row
        a,b = transform(X,Z)
        predictions = {'calendar_baseline':predict(a,y[tr],b,{},42,root/'final')}
        c,d = transform(x.loc[tr],z.loc[te])
        predictions['static_baseline'] = predict(c,y[tr],d,{},42,root/'static')
        for goal,indices in row['selections'].items():
            predictions['tuned_'+goal] = np.mean([
                predict(a,y[tr],b,row['trials'][idx]['params'],seed,root/'final')
                for idx in indices for seed in (42,137,251)],axis=0)
        for tag,p in predictions.items():
            m = metrics(target,p,months)
            draws = []
            score(target,p,tid[te],bootstrap_out=draws)
            if tag=='calendar_baseline':
                ref = np.asarray(draws)
            m['paired_auc_delta_vs_calendar_95'] = np.percentile(np.asarray(draws)-ref,[2.5,97.5]).tolist()
            row['results'][tag] = m
            print(f"{tag}: AUC {m['auc']:.6f} | within {m['within_month_auc']:.6f} | AP {m['ap']:.6f} | lift {m['lift']:.4f} | Brier {m['brier']:.6f}",flush=True)
        tmp = out.with_suffix('.tmp')
        tmp.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
        tmp.replace(out)
        print('Aggregate checkpoint:',out)
    print('Share aggregate only:',out)


if __name__=='__main__':
    main()
