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
    def __init__(self, width, static):
        super().__init__()
        self.gru = nn.GRU(width, 24, batch_first=True)
        self.head = nn.Sequential(nn.Linear(24+static, 32), nn.ReLU(),
                                  nn.Dropout(0.15), nn.Linear(32, 1))

    def forward(self, seq, x):
        _, h = self.gru(seq)
        return self.head(torch.cat([h[-1], x], dim=1)).flatten()


def neural(train, test, y, device, epochs):
    torch.manual_seed(42)
    model = Model(train[0].shape[-1], train[1].shape[-1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    loss = nn.BCEWithLogitsLoss()
    a,b = [torch.tensor(t, dtype=torch.float32, device=device) for t in train]
    target = torch.tensor(y, dtype=torch.float32, device=device)
    for epoch in range(epochs):
        model.train()
        for ix in torch.randperm(len(y), device=device).split(512):
            opt.zero_grad(set_to_none=True)
            value = loss(model(a[ix], b[ix]), target[ix])
            if not torch.isfinite(value):
                raise ValueError('Non-finite training loss')
            value.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        print('Epoch', epoch+1, 'of', epochs, flush=True)
    model.eval()
    with torch.no_grad():
        u,v = [torch.tensor(t, dtype=torch.float32, device=device) for t in test]
        return torch.cat([model(i,j).sigmoid() for i,j in zip(u.split(512),v.split(512))]).cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--sample2', type=Path, default=DATA/'fix16_sample2'/'sample2.duckdb')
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
    del parts
    if len(y) != (222516 if args.full else 30744):
        raise ValueError('Unexpected training size')
    prep = make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler())
    a,b = prep.fit_transform(x),prep.transform(z)
    scaler = StandardScaler().fit(q.reshape(-1,11))
    q = scaler.transform(q.reshape(-1,11)).reshape(q.shape)
    s = scaler.transform(s.reshape(-1,11)).reshape(s.shape)
    out = DATA/'fix20'/datetime.now().strftime('summary_%Y%m%d_%H%M%S.json')
    out.parent.mkdir(parents=True,exist_ok=True)
    report = dict(training_samples=samples, training_stays=len(y), evaluation_sample=2,
                  device=device, epochs=8, seed=42, versions={k:version(k) for k in
                  ['duckdb','scikit-learn','catboost','torch','numpy','pandas']}, results={})
    print('Aggregate report:',out,flush=True)
    reference = []
    def record(name, p):
        draws = []
        m = score(labels,p,ids,bootstrap_out=draws)
        if not reference:
            reference.extend(draws)
        m['paired_auc_delta_interval'] = np.percentile(
            np.asarray(draws)-reference,[2.5,97.5]).tolist()
        m['delta_auc'] = m['auc']-report['results'].get('catboost',m)['auc']
        m['hits'] = round(m['deciles'][-1]['observed']*m['deciles'][-1]['stays'])
        report['results'][name] = m
        tmp = out.with_suffix('.tmp')
        tmp.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
        tmp.replace(out)
        print(f"{name}: AUC {m['auc']:.6f} | AP {m['ap']:.6f} | lift {m['top_lift']:.4f} | hits {m['hits']}",flush=True)
    cat = CatBoostClassifier(**PARAMS).fit(a,y).predict_proba(b)[:,1]
    record('catboost',cat)
    for name, left, right in [('sequence_only',a[:,:0],b[:,:0]),('hybrid',a,b)]:
        print('Training',name,flush=True)
        p = neural((q,left),(s,right),y,device,report['epochs'])
        record(name,p)
        if name=='hybrid':
            record('equal_blend',0.5*cat+0.5*p)
    print('Share this aggregate file:',out)


if __name__ == '__main__':
    main()
