"""Repeat the shuffled-label control with and without prevalence initialisation."""
import json

import run_fix19 as exp
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def run(reader=exp.extract):
    seen = set()
    test, labels, _ = reader(2, seen)
    blocks = [reader(n, seen) for n in exp.TRAIN]
    train = pd.concat([b[0] for b in blocks], ignore_index=True)
    y = np.concatenate([b[1] for b in blocks])
    v1 = exp.v1
    prep = v1.make_pipeline(v1.SimpleImputer(strategy='median', add_indicator=True),
                            v1.StandardScaler())
    x = prep.fit_transform(train)
    z = prep.transform(test)
    results = []
    exp.WORK.mkdir(parents=True, exist_ok=True)
    for seed in (42, 137, 251, 389, 503):
        target = np.random.default_rng(seed).permutation(y)
        if np.array_equal(y, target) or y.sum() != target.sum():
            raise ValueError('Invalid permutation')
        shuffled_test = np.random.default_rng(seed+1).permutation(labels)
        for start in (False, True):
            model = v1.CatBoostClassifier(**v1.PARAMS, boost_from_average=start)
            model.fit(x, target)
            p = model.predict_proba(z)[:, 1]
            row = dict(seed=seed, boost_from_average=start,
                       auc=float(roc_auc_score(labels, p)),
                       shuffled_test_auc=float(roc_auc_score(shuffled_test, p)))
            results.append(row)
            print(row, flush=True)
            (exp.WORK / 'controls.json').write_text(json.dumps(results, indent=2))


if __name__ == '__main__':
    run()
