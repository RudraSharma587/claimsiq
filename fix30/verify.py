import json,time
import numpy as np
from fastapi.testclient import TestClient
from .api import make_api
from .scoring import active

def verify(folder):
    body=json.loads((folder/'example.json').read_text())
    path='/predict-readmission'
    with TestClient(make_api(folder)) as client:
        def post(payload):
            return client.post(path,json=payload)
        assert post({}).status_code==422
        assert post(dict(body,unexpected=True)).status_code==422
        assert post(dict(body,stay_id='unknown')).status_code==404
        r=post(body)
        assert r.status_code==200,r.text
        print(json.dumps(r.json(),indent=2))
        with client.app.state.predictor.lock:
            pairs=client.app.state.predictor.db.execute('select desynpuf_id,clm_id from keys30 limit 100').fetchall()
        times=[]
        for b,s in pairs:
            start=time.perf_counter()
            response=post(dict(beneficiary_id=b,stay_id=s))
            elapsed=1000*(time.perf_counter()-start)
            assert response.status_code==200
            obj=response.json()
            assert 0<=obj['probability']<=1 and 1<=obj['risk_decile']<=10 and len(obj['top_drivers'])==3
            times.append([obj['lookup_ms'],obj['scoring_total_ms'],elapsed])
    stats={name:dict(zip(['p50_ms','p95_ms'],np.percentile(col,[50,95]).round(4).tolist()))
           for name,col in zip(['lookup','score_including_lookup_and_shap','in_process_http'],zip(*times))}
    stats['requests']=len(times)
    print(json.dumps(stats,indent=2))
    (folder/'latency.json').write_text(json.dumps(stats,indent=2))
    print('Local request body:',folder/'example.json')

if __name__=='__main__':
    verify(active())
