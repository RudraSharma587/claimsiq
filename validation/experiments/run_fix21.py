"""Offline sequence benchmark. No downloads or API calls."""
import argparse
import json
from datetime import datetime
from pathlib import Path
from importlib.metadata import version

from metrics16 import PARAMS, score
from base20 import extract, people
import duckdb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data'
STREAMS = [
    ('stays9', 'dis9', 'adm9', '0.0'),
    ('outpatient_claims', 'clm_thru_dt', 'clm_from_dt', 'clm_pmt_amt'),
    ('carrier_claims', 'clm_thru_dt', 'clm_from_dt', 'clm_pmt_amt'),
    ('prescription_drug_events', 'srvc_dt', 'srvc_dt', 'tot_rx_cst_amt'),
]


def sequence(con, n):
    # 26 ordered two-week bins. The oldest bin includes day 365.
    result = np.zeros((n, 26, 12), dtype=np.float32)
    for j, (table, end, start, cost) in enumerate(STREAMS):
        amount = '0.0' if j == 0 else 'c.' + cost
        exclude = 'AND a.clm_id <> c.clm_id' if j == 0 else ''
        rows = con.execute(f"""
            SELECT a.idx9, 25 - least(25, (a.adm9::DATE - c.{end} - 1) // 14) AS bucket,
                   count(*) AS events, count(distinct c.{end}) AS days_active,
                   sum(greatest(0.0, {amount}))::DOUBLE AS paid
            FROM anchors9 a JOIN {table} c ON c.desynpuf_id=a.desynpuf_id
            WHERE c.{end} BETWEEN a.adm9::DATE-365 AND a.adm9::DATE-1
                  AND c.{start}<=c.{end} {exclude}
            GROUP BY 1,2
        """).df()
        result[rows.idx9.to_numpy(dtype=int),rows.bucket.to_numpy(dtype=int),3*j:3*j+3] = (
            rows[['events','days_active','paid']].to_numpy())
    # Drop constant inpatient spending. Prior completed stays contribute counts only.
    return np.log1p(np.delete(result, 2, axis=2))


def load(path, sample, seen):
    print('Reading sample', sample, flush=True)
    with duckdb.connect(str(path), read_only=True) as con:
        con.execute('SET threads=4')
        members = people(con)
        if not members or None in members or seen.intersection(members):
            raise ValueError('Invalid or overlapping beneficiaries')
        seen.update(members)
        x, frame, audit = extract(con, sample == 1)
        if not set(frame.desynpuf_id) <= members or set(frame.readmitted_30d) != {0,1}:
            raise ValueError('Check beneficiary IDs and labels')
        seq = sequence(con, len(frame))
    return x, seq, frame.readmitted_30d.to_numpy(dtype=np.int64), frame.desynpuf_id.to_numpy()


class Model(nn.Module):
    def __init__(self, width, static, hidden):
        super().__init__()
        self.gru = nn.GRU(width, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden+static, 32), nn.ReLU(),
                                  nn.Dropout(0.15), nn.Linear(32, 1))

    def forward(self, seq, x):
        _, h = self.gru(seq)
        return self.head(torch.cat([h[-1], x], dim=1)).flatten()


def neural(train, test, y, device, epochs, seed, hidden):
    torch.manual_seed(seed)
    model = Model(train[0].shape[-1], train[1].shape[-1], hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    loss = nn.BCEWithLogitsLoss()
    a,b = [torch.tensor(t, dtype=torch.float32, device=device) for t in train]
    target = torch.tensor(y, dtype=torch.float32, device=device)
    checkpoints = []
    for epoch in range(max(epochs)):
        model.train()
        for ix in torch.randperm(len(y), device=device).split(512):
            opt.zero_grad(set_to_none=True)
            value = loss(model(a[ix], b[ix]), target[ix])
            if not torch.isfinite(value):
                raise ValueError('Non-finite training loss')
            value.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        print('Epoch', epoch+1, "of", max(epochs), flush=True)
        if epoch+1 in epochs:
            model.eval()
            with torch.no_grad():
                u,v = [torch.tensor(t,dtype=torch.float32,device=device) for t in test]
                p = torch.cat([model(i,j).sigmoid() for i,j in zip(u.split(512),v.split(512))])
                checkpoints.append(p.cpu().numpy())
    return np.column_stack(checkpoints)


from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
import hashlib

CONFIG = [(42,24),(137,24),(251,48)]
EPOCHS = [4,6,8,10]


def fit_predict(x,q,y,z,s,device,cache,epochs):
    if cache.exists():
        print('Resuming from',cache.name,flush=True)
        with np.load(cache,allow_pickle=False) as saved:
            return saved['pred']
    prep = make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler())
    a,b = prep.fit_transform(x),prep.transform(z)
    scaler = StandardScaler().fit(q.reshape(-1,11))
    u = scaler.transform(q.reshape(-1,11)).reshape(q.shape)
    v = scaler.transform(s.reshape(-1,11)).reshape(s.shape)
    pred = [CatBoostClassifier(**PARAMS).fit(a,y).predict_proba(b)[:,1,None]]
    for (seed,hidden),checkpoints in zip(CONFIG,epochs):
        print('Hybrid GRU seed',seed,'width',hidden,flush=True)
        pred.append(neural((u,a),(v,b),y,device,checkpoints,seed,hidden))
    result = np.column_stack(pred)
    if not np.isfinite(result).all():
        raise ValueError('Invalid predictions')
    temp = cache.with_suffix('.tmp')
    with temp.open('wb') as f:
        np.savez_compressed(f,pred=result)
    temp.replace(cache)
    return result


def logits(p):
    p = np.clip(p,1e-6,1-1e-6)
    return np.log(p/(1-p))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu',action='store_true')
    parser.add_argument('--full',action='store_true',help='Include samples 3 to 7')
    parser.add_argument('--sample2',type=Path,default=DATA/'fix16_sample2'/'sample2.duckdb')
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
    for file in sorted(Path(__file__).parent.glob('*.py')):
        key.update(file.read_bytes())
    for arr in (x.to_numpy(),q,y,z.to_numpy(),s,groups.astype(str),ids.astype(str)):
        key.update(np.ascontiguousarray(arr).tobytes())
    work = DATA/'fix21'
    cache = work/'cache'/key.hexdigest()[:20]
    cache.mkdir(parents=True,exist_ok=True)
    splits = StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=42)
    oof = np.full((len(y),1+len(CONFIG)*len(EPOCHS)),np.nan)
    for fold,(tr,va) in enumerate(splits.split(x,y,groups),1):
        print('Development fold',fold,'of 3',flush=True)
        if set(groups[tr]).intersection(groups[va]):
            raise ValueError('Beneficiary overlap')
        oof[va] = fit_predict(x.iloc[tr],q[tr],y[tr],x.iloc[va],q[va],device,
                              cache/f'fold{fold}.npz',[EPOCHS]*len(CONFIG))
    if not np.isfinite(oof).all():
        raise ValueError('Missing OOF predictions')
    selected,chosen,search = [0],[],[]
    for i,config in enumerate(CONFIG):
        start = 1+i*len(EPOCHS)
        scores = [float(roc_auc_score(y,oof[:,start+j])) for j in range(len(EPOCHS))]
        j = int(np.argmax(scores))
        selected.append(start+j)
        chosen.append(EPOCHS[j])
        search.append(scores)
    dev = oof[:,selected]
    mean = dev[:,1:].mean(axis=1)
    grid = [i/10 for i in range(11)]
    aucs = [float(roc_auc_score(y,w*dev[:,0]+(1-w)*mean)) for w in grid]
    weight = grid[int(np.argmax(aucs))]
    stack = LogisticRegression(max_iter=1000).fit(logits(dev),y)
    print('Selected epochs',chosen,'CatBoost weight',weight,flush=True)
    # Keep epoch 8 for the original seed-42 Fix 20 hybrid comparison.
    checkpoints = [sorted({e,8}) if i==0 else [e] for i,e in enumerate(chosen)]
    final = fit_predict(x,q,y,z,s,device,cache/('full_'+'_'.join(map(str,chosen))+'.npz'),checkpoints)
    ref = (final[:,0]+final[:,1+checkpoints[0].index(8)])/2
    offsets = [1+sum(len(t) for t in checkpoints[:i])+t.index(chosen[i])
               for i,t in enumerate(checkpoints)]
    features = final[:,[0]+offsets]
    cat = features[:,0]
    avg = features[:,1:].mean(axis=1)
    predictions = dict(catboost=cat,fix20_equal=ref,hybrid_mean=avg,
                       weighted=weight*cat+(1-weight)*avg,
                       logistic_stack=stack.predict_proba(logits(features))[:,1])
    report = dict(samples=samples,training_stays=len(y),evaluation_sample=2,device=device,
                  versions=versions,seed_width=CONFIG,epoch_grid=EPOCHS,epoch_auc=search,
                  selected_epochs=chosen,cat_weight_grid=grid,weight_auc=aucs,cat_weight=weight,
                  stack_coef=stack.coef_.tolist(),stack_intercept=stack.intercept_.tolist(),results={})
    out = work/datetime.now().strftime('summary_%Y%m%d_%H%M%S.json')
    draws = {}
    for name,p in predictions.items():
        vals = []
        m = score(labels,p,ids,bootstrap_out=vals)
        draws[name] = np.asarray(vals)
        m['hits'] = round(m['deciles'][-1]['observed']*m['deciles'][-1]['stays'])
        m['calibration_gap'] = m['predicted']-m['observed']
        report['results'][name] = m
    for name,m in report['results'].items():
        for baseline in ['catboost','fix20_equal']:
            m['vs_'+baseline] = dict(delta_auc=m['auc']-report['results'][baseline]['auc'],
                interval=np.percentile(draws[name]-draws[baseline],[2.5,97.5]).tolist())
        print(f"{name}: AUC {m['auc']:.6f} | AP {m['ap']:.6f} | lift {m['top_lift']:.4f} | hits {m['hits']} | Brier {m['brier']:.6f}")
    out.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print('Share aggregate only:',out)


if __name__ == '__main__':
    main()
