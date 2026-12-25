"""Fresh evaluation with the unchanged Fix 29B prompt. No network by default."""
import argparse, hashlib, json, sys, os
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(HERE/'frozen'))
import run_fix29b as frozen
base = frozen.base
ev = base.evaluator

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gemini', action='store_true')
    args = parser.parse_args()
    frozen.enable()
    if not base.TARGET.exists():
        raise SystemExit('Run python fix29/run_fix29.py first.')
    items = json.loads((HERE/'questions.json').read_text())
    assert [q['id'] for q in items] == list(range(3501,3551))
    db = base.Database(base.TARGET)
    try:
        schema = base.nl2sql.describe_schema(db)
        assert 'hospital_stays:' in schema
        for q in items:
            ref = db.run(q['sql'])[1]
            checked = db.run(base.guard.validate(q['sql']))[1]
            if not ref or not ev.same_result(ref, checked, ev.is_ordered(q['sql'])):
                raise ValueError(q['id'])
        print('50/50 reference queries executed and matched after guard validation. No model score yet.')
    finally:
        db.close()
    if not args.gemini:
        return
    if not os.getenv('GEMINI_API_KEY'):
        raise SystemExit('Set GEMINI_API_KEY in your environment.')
    signature = json.dumps([ev.MODEL,items,schema,base.nl2sql.SYSTEM],sort_keys=True)
    folder = ROOT/'data'/'fix35'/hashlib.sha256(signature.encode()).hexdigest()[:16]
    folder.mkdir(parents=True,exist_ok=True)
    (folder/'questions_fresh.json').write_text(json.dumps(items,indent=2))
    ev.EVAL_DIR = folder
    ev.VARIANTS['full'] = {'db_path':base.TARGET}
    def save(run,summary):
        rows = json.loads((folder/(run+'_log.json')).read_text())
        assert sorted(r['id'] for r in rows)==list(range(3501,3551))
        summary['correct'] = sum(r['correct'] for r in rows)
        summary['misses'] = [r['id'] for r in rows if not r['correct']]
        summary['api_errors'] = [r['id'] for r in rows if r['status']!=200]
        (folder/'summary.json').write_text(json.dumps(summary,indent=2))
    ev.record = save
    sys.argv=['eval_sql','--questions','questions_fresh.json','--tag','fix35']
    ev.main()
    print('Share aggregate only:',folder/'summary.json')

if __name__=='__main__':
    main()
