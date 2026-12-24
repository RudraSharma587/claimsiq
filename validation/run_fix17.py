"""ClaimsIQ learning curve. Run python validation/run_fix17.py from the root."""
import argparse
import json
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import run_fix16 as v1
import numpy as np
import pandas as pd

WORK = v1.ROOT / 'data' / 'fix17'


def sources(sample):
    if sample not in range(3, 8):
        raise ValueError("Only expansion samples 3 through 7 are allowed")
    result = {name: [url.replace('Sample_1', f'Sample_{sample}')
                        .replace('sample_1', f'sample_{sample}') for url in urls]
              for name, urls in v1.loader.SOURCES.items()}
    result['beneficiary_summary'] = [
        f'{v1.loader.PUF}de1_0_{year}_beneficiary_summary_file_sample_{sample}.zip'
        for year in (2008, 2009, 2010)]
    return result


def database(sample):
    if sample == 1:
        if not v1.DB_PATH.exists():
            raise FileNotFoundError("Run python -m scripts.build_db first")
        return v1.DB_PATH
    if sample == 2:
        with patch.object(v1.loader, 'SOURCES', v1.loader.SOURCES.copy()):
            v1.build()
        return v1.DB2
    urls = sources(sample)
    directory = WORK / f'sample{sample}'
    db = directory / f'sample{sample}.duckdb'
    if not db.exists():
        raw = directory / 'raw'
        with patch.object(v1.loader, 'SOURCES', urls):
            errors = v1.loader.download(raw)
            if errors:
                raise RuntimeError(str(errors))
            print(v1.loader.load(raw, db), flush=True)
    return db


def cohort(sample, seen):
    print('Loading sample', sample, flush=True)
    with v1.duckdb.connect(str(database(sample)), read_only=True) as con:
        people = v1.people(con)
        if not people or None in people or not seen.isdisjoint(people):
            raise ValueError('Missing or overlapping beneficiaries')
        x, frame, audit = v1.extract(con, sample == 1)
    if not set(frame.desynpuf_id) <= people or set(frame.readmitted_30d) != {0, 1}:
        raise ValueError('Invalid cohort keys or labels')
    seen.update(people)
    return x, frame.readmitted_30d.astype(int).to_numpy(), frame.desynpuf_id.to_numpy(), audit


def predict(x, y, test):
    if not x.columns.equals(test.columns):
        raise ValueError('Feature mismatch')
    prep = v1.make_pipeline(v1.SimpleImputer(strategy='median', add_indicator=True),
                            v1.StandardScaler())
    model = v1.CatBoostClassifier(**v1.PARAMS)
    model.fit(prep.fit_transform(x), y)
    return model.predict_proba(prep.transform(test))[:, 1]


def run(last):
    if last not in range(2, 8):
        raise ValueError('Choose 2 through 7')
    WORK.mkdir(parents=True, exist_ok=True)
    seen = set()
    test, labels, ids, audit = cohort(2, seen)
    if len(test) != 38501 or len(set(ids)) != 27785 or labels.sum() != 2590:
        raise ValueError('Sample 2 changed')
    report = dict(evaluation_sample=2, features=list(test.columns), params=v1.PARAMS,
                  versions={k: version(k) for k in ('duckdb', 'catboost', 'scikit-learn',
                                                    'pandas', 'numpy')},
                  audits={2: audit}, curve=[])
    output = WORK / f'curve_through_{last}.json'
    samples, blocks, targets = [], [], []
    for number in [1, *range(3, last + 1)]:
        x, y, _, audit = cohort(number, seen)
        if not x.columns.equals(test.columns):
            raise ValueError('Feature mismatch')
        samples.append(number)
        blocks.append(x)
        targets.append(y)
        report['audits'][number] = audit
        train = pd.concat(blocks, ignore_index=True)
        probs = predict(train, np.concatenate(targets), test)
        draws = []
        metrics = v1.score(labels, probs, ids, bootstrap_out=draws)
        if number == 1:
            baseline = metrics['auc']
            reference_draws = np.asarray(draws)
        # Same ordered evaluation rows and seed give paired beneficiary draws.
        metrics['paired_delta_percentiles'] = np.percentile(
            np.asarray(draws) - reference_draws, [2.5, 97.5]).tolist()
        metrics.update(training_samples=samples.copy(), training_stays=len(train),
                       delta_auc=metrics['auc'] - baseline)
        report['curve'].append(metrics)
        temp = output.with_suffix('.tmp')
        temp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
        temp.replace(output)
        print(f"{samples} | {len(train)} stays | AUC {metrics['auc']:.5f} | "
              f"AP {metrics['ap']:.5f} | lift {metrics['top_lift']:.3f}", flush=True)
    print('Aggregate results:', output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through', type=int, choices=range(2, 8), default=7,
                        help='Last sample to load. Use 2 for baseline only.')
    run(parser.parse_args().through)
