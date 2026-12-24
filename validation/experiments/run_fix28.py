"""Offline calendar sensitivity and ensemble selection on synthetic claims."""
import argparse, hashlib, json
from pathlib import Path
from datetime import datetime
from importlib.metadata import version
from net import (torch, pd, np, duckdb, extract, people, sequence, neural, train,
                 prepare, save, CatBoostClassifier, PARAMS, score, DATA)
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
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


def cache_key(number,header,arrays):
    key = hashlib.sha256(str(header).encode())
    for file in sorted(Path(__file__).parent.glob('*.py')):
        key.update(file.read_bytes())
    for arr in arrays:
        key.update(np.ascontiguousarray(arr).tobytes())
    return key.hexdigest()[:20]


def ranks(p):
    return pd.DataFrame(p).rank(pct=True).to_numpy().mean(axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary',type=Path,required=True)
    parser.add_argument('--pooled-only',action='store_true')
    parser.add_argument('--rebuild-neural',action='store_true')
    args = parser.parse_args()
    source = json.loads(args.summary.read_text(encoding='utf-8-sig'))
    windows = ['pooled'] if args.pooled_only else ['pooled','forward_2010','forward_late_2010']
    if source.get('evaluation_sample')!=2 or not set(windows)<=set(source['experiments']):
        raise SystemExit('Use the full Fix 27 summary, or specify --pooled-only.')
    torch.set_num_threads(4)
    device = 'cpu'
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
    groups = np.concatenate([r[4] for r in parts])
    del parts
    if (len(y),len(t),int(t.sum()),len(set(ids)))!=(222516,38501,2590,27785):
        raise ValueError('Unexpected cohort')
    v26 = {k:version(k) for k in ['duckdb','scikit-learn','catboost','torch','numpy','pandas']}
    v27 = {k:version(k) for k in ('duckdb','catboost','scikit-learn','numpy','pandas','optuna')}
    k26 = cache_key(26,(v26,device),(x.to_numpy(),q,y,mo.astype(str),validation,z.to_numpy(),s,tm.astype(str),ids.astype(str)))
    k27 = cache_key(27,v27,(x.to_numpy(),y,mo.astype(str),groups.astype(str),z.to_numpy(),tm.astype(str),ids.astype(str)))
    prev26 = DATA/'fix26'/'cache'/k26
    prev27 = DATA/'fix27'/'cache'/k27
    work = DATA/'fix28'
    work.mkdir(exist_ok=True)
    root = work/'cache'/(k26+'_'+k27)
    out = work/datetime.now().strftime('summary_%Y%m%d_%H%M%S_%f.json')
    report = dict(source=args.summary.name,versions=dict(v26,**v27),evaluation_sample=2,
                  weights_order=['tuned_cat','hybrid','attention'],experiments={})
    masks = {'pooled':(np.ones(len(y),bool),np.ones(len(t),bool)),
             'forward_2010':(mo<='2009-11',(tm>='2010-01')&(tm<='2010-11')),
             'forward_late_2010':(mo<='2010-05',(tm>='2010-07')&(tm<='2010-11'))}
    for name in windows:
        tr,te = masks[name]
        a,b = tr & ~validation,tr & validation
        info = source['experiments'][name]
        if info['training_stays']!=int(tr.sum()):
            raise ValueError('Training size mismatch')
        params = [info['trials'][i]['params'] for i in info['selections']['auc']]
        allowed = {'depth','iterations','learning_rate','l2_leaf_reg','random_strength','scale_pos_weight'}
        if not params or any(set(p)-allowed for p in params):
            raise ValueError('Unexpected search settings')
        section = dict(params=params,models={},selection={})
        report['experiments'][name] = section
        for mode in ('static','combined'):
            print(name,mode,flush=True)
            X,Z = design(x,mo,mode),design(z,tm,mode)
            def inputs(stage,left,right,features,seq):
                old = prev26/name/mode/stage
                current = root/name/mode/stage
                complete = lambda d: all((d/f).is_file() for f in ('pair.npz','attention.npz'))
                path = old if complete(old) else current/'neural'
                if not complete(path) and not args.rebuild_neural:
                    raise SystemExit('No matching neural cache at '+str(old)+'; add --rebuild-neural to allow local retraining.')
                raw = fit(X.loc[left],q[left],y[left],features.loc[right],seq[right],device,path)
                u,v = transform(X.loc[left],features.loc[right])
                tuned = []
                for p in params:
                    for seed in (42,137,251):
                        sig = hashlib.sha256(json.dumps([p,seed],sort_keys=True).encode()).hexdigest()[:24]
                        oldcat = prev27/name/'final'
                        reuse = stage=='final' and mode=='combined' and (oldcat/(sig+'.npy')).is_file()
                        folder = oldcat if reuse else current/'trees'
                        tuned.append(predict(u,y[left],v,p,seed,folder))
                return raw,np.column_stack([np.mean(tuned,axis=0),raw[:,1:]])
            rawdev,dev = inputs('dev',a,b,X,q)
            oldbest,_ = choose(y[b],rawdev,mo[b])
            best,grid = choose(y[b],dev,mo[b])
            stack = LogisticRegression(max_iter=1000).fit(logit(dev).reshape(dev.shape),y[b])
            section['selection'][mode] = dict(original=oldbest,best=best,grid=grid,
                  coefficients=stack.coef_.tolist(),intercept=stack.intercept_.tolist())
            print('Selected weights',best['weights'],flush=True)
            raw,test = inputs('final',tr,te,Z,s)
            preds = dict(fix26=raw@oldbest['weights'],tuned_cat=test[:,0],
                fixed_swap=test@oldbest['weights'],tuned_blend=test@best['weights'],
                logistic_stack=stack.predict_proba(logit(test).reshape(test.shape))[:,1],
                rank_mean=ranks(test))
            for tag,p in preds.items():
                m = metrics(t[te],p,tm[te])
                if tag=='rank_mean':
                    del m['predicted'],m['brier']
                draws = []
                score(t[te],p,ids[te],bootstrap_out=draws)
                if tag=='fix26':
                    ref = np.asarray(draws)
                    ref_auc = m['auc']
                m.update(delta_vs_fix26=m['auc']-ref_auc,
                         paired_interval=np.percentile(np.asarray(draws)-ref,[2.5,97.5]).tolist())
                section['models'][mode+'_'+tag] = m
                print(f"{tag} AUC {m['auc']:.6f} | within {m['within_month_auc']:.6f} | AP {m['ap']:.6f} | lift {m['lift']:.4f}",flush=True)
            temp = out.with_suffix('.tmp')
            temp.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
            temp.replace(out)
            print('Checkpoint',out,flush=True)
    print('Share aggregate only:',out)


if __name__=='__main__':
    main()
