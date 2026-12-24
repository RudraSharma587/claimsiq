"""Run from the project root with python validation/run_fix19.py."""
import json
from importlib.metadata import version

import run_fix17 as prev
from codes19 import FAMILIES, history
import pandas as pd
import numpy as np

v1 = prev.v1
TRAIN = (1, 3, 4, 5, 6, 7)
WORK = v1.ROOT / 'data' / 'fix19'


def extract(sample, seen):
    print('Loading', sample, flush=True)
    with v1.duckdb.connect(str(prev.database(sample)), read_only=True) as con:
        people = v1.people(con)
        if not people or None in people or seen.intersection(people):
            raise ValueError('Invalid or overlapping beneficiaries')
        x, frame, audit = v1.extract(con, sample == 1)
        if not set(frame.desynpuf_id) <= people or set(frame.readmitted_30d) != {0, 1}:
            raise ValueError('Invalid keys or labels')
        features = history(con, x, frame)
    seen.update(people)
    return pd.concat([x, features], axis=1), frame.readmitted_30d.astype(int).to_numpy(), frame.desynpuf_id.to_numpy()


def designs(base):
    extra = sum(FAMILIES.values(), [])
    sensitive = {'prior_paid_365d', 'days_since_last_discharge',
                 'prior_outpatient_paid_365d', 'prior_carrier_paid_365d'}
    reduced = [c for c in base if c not in sensitive]
    return {'baseline': base, 'combined': base + extra,
            **{k: base + cols for k, cols in FAMILIES.items()},
            'codes_only': extra, 'shuffled_labels': base + extra,
            'reduced_base': reduced, 'reduced_combined': reduced + extra}


def run(reader=extract):
    WORK.mkdir(parents=True, exist_ok=True)
    seen = set()
    test, labels, ids = reader(2, seen)
    blocks = [reader(n, seen) for n in TRAIN]
    train = pd.concat([b[0] for b in blocks], ignore_index=True)
    y = np.concatenate([b[1] for b in blocks])
    old = json.loads((v1.ROOT / 'benchmarks/fix17.json').read_text())
    base = old['features']
    variants = designs(base)
    if (len(train), len(test), len(set(ids)), labels.sum()) != (222516, 38501, 27785, 2590):
        raise ValueError('Changed cohort')
    for frame in [test, *(b[0] for b in blocks)]:
        if list(frame) != variants['combined'] or not frame.columns.is_unique:
            raise ValueError('Feature mismatch')
    report = dict(training_samples=TRAIN, training_stays=len(train), evaluation_sample=2,
                  parameters=v1.PARAMS, baseline=base, families=FAMILIES,
                  removed=sorted(set(base)-set(variants['reduced_base'])),
                  versions={k: version(k) for k in old['versions']}, results={})
    output = WORK / 'results.json'
    for name, cols in variants.items():
        target = np.random.default_rng(42).permutation(y) if name == 'shuffled_labels' else y
        probs = prev.predict(train[cols], target, test[cols])
        draws = []
        m = v1.score(labels, probs, ids, bootstrap_out=draws)
        if name == 'baseline' and abs(m['auc'] - old['curve'][-1]['auc']) > 1e-5:
            raise ValueError('Baseline changed. Check inputs and dependency versions.')
        if name in ('baseline', 'reduced_base'):
            reference = name
            ref_draws = np.asarray(draws)
            ref_auc = m['auc']
        m.update(inputs=len(cols), reference=reference, delta_auc=m['auc'] - ref_auc,
                 paired_interval=np.percentile(np.asarray(draws)-ref_draws, [2.5,97.5]).tolist(),
                 top_hits=round(m['deciles'][-1]['observed'] * m['deciles'][-1]['stays']))
        report['results'][name] = m
        tmp = output.with_suffix('.tmp')
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
        tmp.replace(output)
        print(f"{name}: AUC {m['auc']:.6f} | AP {m['ap']:.6f} | lift {m['top_lift']:.4f}", flush=True)
    print(output)


if __name__ == '__main__':
    run()
