"""Offline, discharge-time synthetic readmission experiment."""
import sys, json, hashlib, argparse
from pathlib import Path
from datetime import datetime
from importlib.metadata import version
ENGINE = Path(__file__).resolve().parent
sys.path.insert(0,str(ENGINE))
from run_fix21 import (load, fit_predict, score, PARAMS, CatBoostClassifier,
                       SimpleImputer, StandardScaler, make_pipeline, torch, nn, np, pd)
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

DATA = ENGINE.parents[1]/'data'
GRID = [(32,.15),(64,.15),(96,.15),(64,.30)]


class Attention(nn.Module):
    def __init__(self,width,drop,static):
        super().__init__()
        self.gru = nn.GRU(11,width,batch_first=True,bidirectional=True)
        self.attention = nn.Sequential(nn.Linear(2*width,32),nn.Tanh(),nn.Linear(32,1))
        self.head = nn.Sequential(nn.Linear(2*width+static,48),nn.ReLU(),
                                  nn.Dropout(drop),nn.Linear(48,1))

    def forward(self,q,x):
        h,_ = self.gru(q)
        weights = torch.softmax(self.attention(h),dim=1)
        return self.head(torch.cat([(h*weights).sum(dim=1),x],dim=1)).flatten()


def prepare(x,q,z,s):
    prep = make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler())
    a,b = prep.fit_transform(x),prep.transform(z)
    scale = StandardScaler().fit(q.reshape(-1,11))
    return (a,scale.transform(q.reshape(-1,11)).reshape(q.shape),
            b,scale.transform(s.reshape(-1,11)).reshape(s.shape))


def save(path,**data):
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f,**data)
    tmp.replace(path)


def train(arrays,y,device,config,path,validation=None,schedule=None):
    if path.exists():
        print('Reusing',path.name,flush=True)
        with np.load(path,allow_pickle=False) as file:
            return file['pred'],file['rates'].tolist(),file['history'].tolist()
    torch.manual_seed(42)
    a,q,b,s = [torch.tensor(x,dtype=torch.float32,device=device) for x in arrays]
    target = torch.tensor(y,dtype=torch.float32,device=device)
    model = Attention(*config,a.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(),lr=.002)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',factor=.5,patience=1)
    best,stale,rates,history = -1,0,[],[]
    limit = 30 if validation is not None else len(schedule)
    for i in range(limit):
        if schedule is not None:
            opt.param_groups[0]['lr'] = schedule[i]
        rates.append(opt.param_groups[0]['lr'])
        model.train()
        for ix in torch.randperm(len(y),device=device).split(512):
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.binary_cross_entropy_with_logits(model(q[ix],a[ix]),target[ix])
            if not torch.isfinite(loss):
                raise ValueError('Non-finite loss')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        print(config,'epoch',i+1,'of',limit,flush=True)
        if validation is None and i+1 < limit:
            continue
        model.eval()
        with torch.no_grad():
            p = torch.cat([model(u,v).sigmoid() for u,v in zip(s.split(512),b.split(512))]).cpu().numpy()
        if validation is None:
            chosen,selected = p,rates.copy()
            break
        auc = float(roc_auc_score(validation,p))
        print('Validation AUC',round(auc,6),flush=True)
        history.append(auc)
        scheduler.step(auc)
        if auc > best + .0001:
            best,stale,chosen,selected = auc,0,p,rates.copy()
        else:
            stale += 1
            if stale >= 5:
                break
    save(path,pred=chosen,rates=selected,history=history)
    return chosen,selected,history


def quality(y,p):
    k = len(y)//10
    hits = int(y[np.argsort(p,kind='stable')[-k:]].sum())
    return float(roc_auc_score(y,p)),float(hits/k/y.mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu',action='store_true')
    parser.add_argument('--full',action='store_true',help='Include samples 3 to 7')
    parser.add_argument('--sample2',type=Path,default=DATA/'fix16_sample2'/'sample2.duckdb')
    parser.add_argument('--quick',action='store_true')
    args = parser.parse_args()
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
    old = work/'cache'/key.hexdigest()[:20]/'full_4_10_10.npz'
    work = DATA/'fix22'
    key.update(Path(__file__).read_bytes())
    cache = work/'cache'/key.hexdigest()[:20]
    cache.mkdir(parents=True,exist_ok=True)
    tr,va = next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=2201).split(x,y,groups))
    if set(groups[tr]) & set(groups[va]):
        raise ValueError('Group overlap')
    dev = prepare(x.iloc[tr],q[tr],x.iloc[va],q[va])
    cat = CatBoostClassifier(**PARAMS).fit(dev[0],y[tr]).predict_proba(dev[2])[:,1]
    candidates,logs = [],[]
    for width,drop in GRID[:1] if args.quick else GRID:
        p,rates,history = train(dev,y[tr],device,(width,drop),
                                cache/f'val_{width}_{drop}.npz',validation=y[va])
        logs.append(dict(width=width,dropout=drop,auc_history=history,rates=rates))
        for i in range(11):
            w = i/10
            auc,lift = quality(y[va],w*cat+(1-w)*p)
            candidates.append(dict(width=width,dropout=drop,cat_weight=w,
                                  epochs=len(rates),auc=auc,lift=lift))
    # Predefined rule: maximise lift within one thousandth of best AUC.
    floor = max(c['auc'] for c in candidates)-.001
    winner = max((c for c in candidates if c['auc']>=floor),key=lambda c:(c['lift'],c['auc']))
    print('Development choice',winner,flush=True)
    del dev
    width,drop = winner['width'],winner['dropout']
    rates = next(t['rates'] for t in logs if t['width']==width and t['dropout']==drop)
    p,_,_ = train(prepare(x,q,z,s),y,device,(width,drop),
                  cache/f"final_{width}_{drop}.npz",schedule=rates)
    # Reuse only an exact Fix 21 fingerprint, otherwise repeat its frozen recipe.
    check = old if old.is_file() else cache/'reference.npz'
    ref = fit_predict(x,q,y,z,s,device,check,[[4,8],[10],[10]])
    if ref.shape != (len(labels),5) or not np.isfinite(ref).all():
        raise ValueError('Invalid reference cache')
    cat = ref[:,0]
    w = winner['cat_weight']
    preds = dict(catboost=cat,fix20_equal=.5*(cat+ref[:,2]),
                 fix21_weighted=.4*cat+.6*ref[:,[1,3,4]].mean(axis=1),
                 attention=p,fix22=w*cat+(1-w)*p)
    report = dict(samples=samples,training_stays=len(y),validation_stays=len(va),
                  evaluation_sample=2,versions=versions,device=device,quick=args.quick,
                  validation_grid=candidates,training=logs,selection=winner,results={})
    draws = {}
    for name,prob in preds.items():
        vals = []
        m = score(labels,prob,ids,bootstrap_out=vals)
        draws[name] = np.asarray(vals)
        m['hits'] = round(m['deciles'][-1]['observed']*m['deciles'][-1]['stays'])
        report['results'][name] = m
    for name,m in report['results'].items():
        for base in ['fix20_equal','fix21_weighted']:
            m['vs_'+base] = dict(delta_auc=m['auc']-report['results'][base]['auc'],
                interval=np.percentile(draws[name]-draws[base],[2.5,97.5]).tolist())
        print(f"{name}: AUC {m['auc']:.6f} | AP {m['ap']:.6f} | lift {m['top_lift']:.4f} | hits {m['hits']} | Brier {m['brier']:.6f}")
    out = work/datetime.now().strftime('summary_%Y%m%d_%H%M%S.json')
    out.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print('Share aggregate only:',out)


if __name__ == '__main__':
    main()
