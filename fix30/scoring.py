import json, time, threading
from pathlib import Path
import numpy as np
from scipy.special import expit
import duckdb
from catboost import CatBoostClassifier,Pool

OUT=Path(__file__).resolve().parents[1]/'data'/'fix30'

def active():
    return OUT/(OUT/'active.txt').read_text().strip()

class Predictor:
    def __init__(self,folder):
        self.meta=json.loads((folder/'metadata.json').read_text())
        self.model=CatBoostClassifier()
        self.model.load_model(str(folder/'model.cbm'))
        self.db=duckdb.connect(str(folder/'features.duckdb'),read_only=True,
                               config={'enable_external_access':False,'lock_configuration':True})
        self.lock=threading.Lock()
        if [r[0] for r in self.db.execute('describe layout30').fetchall()][2:]!=self.meta['names']:
            raise ValueError('Incorrect feature order')

    def close(self):
        self.db.close()

    def predict(self,beneficiary,stay):
        start=time.perf_counter()
        with self.lock:
            before=time.perf_counter()
            row=self.db.execute('SELECT vector FROM lookup_vectors WHERE lookup_key=?',
                                [beneficiary+":"+stay]).fetchone()
            lookup=(time.perf_counter()-before)*1000
            if row is None:
                raise KeyError('Unknown stay')
            pool=Pool(np.array([row[0]],dtype=float))
            raw=float(self.model.predict(pool,prediction_type='RawFormulaVal',thread_count=1)[0])
            shap=self.model.get_feature_importance(pool,type='ShapValues',thread_count=1)[0]
        if not np.isclose(shap.sum(),raw,atol=1e-6):
            raise ValueError('SHAP sum mismatch')
        m=self.meta
        p=float(expit(m['slope']*raw+m['intercept']))
        vals=shap[:-1]*m['slope']
        drivers=[dict(feature=m['names'][i],log_odds_contribution=float(vals[i]))
                 for i in np.argsort(-np.abs(vals))[:3]]
        return dict(model_version=m['version'],synthetic_only=True,probability=p,
                    risk_decile=int(np.searchsorted(m['cuts'],p,side='right'))+1,
                    top_drivers=drivers,lookup_ms=round(lookup,4),
                    scoring_total_ms=round((time.perf_counter()-start)*1000,4))
