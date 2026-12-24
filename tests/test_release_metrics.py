import json
from pathlib import Path
from math import isclose
from validation.metrics16 import score

def test_sample2_totals():
    report = json.loads((Path(__file__).resolve().parents[1]/'benchmarks/sample2.json').read_text())
    counts = report['deciles_low_to_high_observed_counts']
    sizes = report['decile_sizes']
    assert sum(sizes) == report['stays']
    assert isclose(sum(counts)/sum(sizes),report['observed'])
    assert isclose(counts[-1]/sizes[-1]/report['observed'],report['top_lift'])
    assert isclose(sum(x*n for x,n in zip(report['decile_mean_prediction'],sizes))/sum(sizes),report['predicted'])

def test_cluster_score_ties():
    r=score([0,1]*100,[.1,.1,.2,.9]*50,list(range(100))*2)
    assert r['auc']==.625
    assert r['people']==100
