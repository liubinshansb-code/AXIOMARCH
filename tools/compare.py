"""Compare completed replays only. Use seed-matched development sets."""
from pathlib import Path
from collections import defaultdict
import csv,json,statistics,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from system import checked
from samples import digest

def load(p):return json.loads(p.read_text(encoding='utf8'))
def compare(files,output):
    identity=None;rows=[];reference=None
    for ev in files:
        run=ev.parent;cfg=checked(run);m=load(run/'manifest.json')
        for name,value in load(ev/'complete.json').items():
            if digest(ev/name)!=value:raise ValueError('Result changed: '+name)
        metrics=load(ev/'metrics.json');proofs=load(ev/'proofs.json')
        signature=(cfg,m['inputs'],list(proofs))
        if identity is None:identity=signature
        elif identity!=signature:raise ValueError('Unmatched evaluation or configuration')
        if reference is None:reference=proofs
        logs=load(run/'epochs.json')
        for key,(hits,expanded,gain,loss) in metrics['models'].items():
            kind=key.split('_')[-1]
            seed=key.split('_')[0] if '_' in key else '-'
            hist=[r for r in logs if str(r['seed'])==seed and r['kind']==kind]
            dev=hist[-1].get('dev','') if hist else ''
            better=sum(bool(t[key]['proof']) and not reference[n][key]['proof'] for n,t in proofs.items())
            worse=sum(not t[key]['proof'] and bool(reference[n][key]['proof']) for n,t in proofs.items())
            rows.append([m['recipe'],kind,seed,m['samples'],dev,hits,expanded,gain,loss,better,worse,run.name,ev.name])
    with output.open('w',newline='',encoding='utf-8-sig') as fp:
        w=csv.writer(fp);w.writerow('recipe model seed training_rows pair_dev solved expanded vs007P_gain vs007P_loss vs_first_gain vs_first_loss run evaluation'.split());w.writerows(rows)
    for r,k in dict.fromkeys((v[0],v[1]) for v in rows):
        these=[v for v in rows if v[0]==r and v[1]==k]
        print(r,k,[v[5] for v in these],round(statistics.mean(v[5] for v in these),2),round(statistics.mean(v[6] for v in these),1))

if __name__=='__main__':
    if len(sys.argv)<3:raise SystemExit('python tools/compare.py output.csv run-id/eval-id [run-id/eval-id ...]')
    out=Path(sys.argv[1])
    if out.exists():raise FileExistsError(out)
    compare([ROOT/'runs'/arg for arg in sys.argv[2:]],out)
