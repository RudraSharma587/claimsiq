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


