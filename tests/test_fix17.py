import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def experiment(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'validation'))
    module = importlib.import_module('run_fix17')
    monkeypatch.setattr(module, 'WORK', tmp_path)
    return module


def test_sample_urls(experiment):
    for n in range(3, 8):
        urls = sum(experiment.sources(n).values(), [])
        assert len(set(urls)) == 8
        assert all(f'sample_{n}' in url.lower() for url in urls)
    for n in (1, 2, 8):
        with pytest.raises(ValueError):
            experiment.sources(n)


def test_overlap_rejected_before_extraction(experiment, monkeypatch):
    monkeypatch.setattr(experiment, 'database', lambda n: ':memory:')
    monkeypatch.setattr(experiment.v1.duckdb, 'connect',
                        lambda *a, **kw: __import__('contextlib').nullcontext())
    monkeypatch.setattr(experiment.v1, 'people', lambda con: {'duplicate'})
    with pytest.raises(ValueError, match='overlapping'):
        experiment.cohort(3, {'duplicate'})


def test_nested_training(experiment, monkeypatch):
    def fixture(n, seen):
        size = 38501 if n == 2 else 20
        ids = np.arange(size) % 27785
        labels = (np.arange(size) < (2590 if n == 2 else 5)).astype(int)
        return pd.DataFrame({'value': [n] * size}), labels, ids, {}

    def predict(x, y, test):
        assert len(x) == len(y)
        assert 2 not in set(x.value)
        assert set(test.value) == {2}
        return np.zeros(len(test))

    def score(y, p, ids, bootstrap_out):
        bootstrap_out.extend([.51, .53])
        return dict(auc=.52, ap=.1, top_lift=1.)

    monkeypatch.setattr(experiment, 'cohort', fixture)
    monkeypatch.setattr(experiment, 'predict', predict)
    monkeypatch.setattr(experiment.v1, 'score', score)
    experiment.run(7)
    rows = json.loads((experiment.WORK / 'curve_through_7.json').read_text())['curve']
    assert [r['training_stays'] for r in rows] == list(range(20, 121, 20))
    assert rows[-1]['training_samples'] == [1, 3, 4, 5, 6, 7]
    assert rows[-1]['paired_delta_percentiles'] == [0, 0]


def test_paired_draws(experiment):
    a, b = [], []
    for output in (a, b):
        experiment.v1.score([0, 1] * 10, np.arange(20) / 20,
                            np.arange(20) // 2, bootstrap_out=output)
    assert len(a) == 500 and a == b
