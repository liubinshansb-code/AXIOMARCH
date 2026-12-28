"""Development-only replay. The language layer is never imported here."""
import argparse,json
from observe import Observer,ev,ROOT,checked,unique,dump,digest
from pathlib import Path

class Audit(Observer):
    def dual(self,g,budget,width):
        before=len(self.records)
        r=super().dual(g,budget,width)
        if before==len(self.records):
            return r
        used=set()
        stack=[g] if r['proof'] else []
        while stack:
            q=stack.pop()
            if q in used: continue
            used.add(q)
            stack.extend(self.links.get(q,()))
        actions=[]
        for q,n,_,hs in self.graph:
            selected=q in used and self.steps.get(q)==n and tuple(self.links.get(q,()))==tuple(hs)
            actions.append(dict(parent=' '.join(q),rule=n,children=[' '.join(h) for h in hs],
                                matches_proof_edge=selected))
        self.records[-1].update(actions=actions,budget=budget,width=width,
                                proof_goals=sorted(' '.join(q) for q in used))
        return r

def replay(run,full=False):
    cfg=checked(run)
    dest=run/('audit-'+unique())
    dest.mkdir()
    Observer.records=[]
    Observer.target=None
    Observer.seed=sorted(run.glob('model_*.npz'))[0].stem[6:]
    original=ev.Solver
    try:
        ev.Solver=Audit
        ev.evaluate(run,dest,cfg,full)
    finally:
        ev.Solver=original
    checked(run)
    proofs=json.loads((dest/'proofs.json').read_text('utf8'))
    cases={n:(group,s['cut']) for group,s in ev.p.read('development').items() for n in s['cases']}
    if len(Observer.records)!=2*len(proofs):raise ValueError('Missing traces')
    for i,(n,models) in enumerate(proofs.items()):
        for j,key in enumerate(('007M',Observer.seed+'_local')):
            rec=Observer.records[2*i+j]
            r=models[key]
            if (rec['statement'],len(rec['expanded']),rec['solved'])!=(r['statement'],r['expanded'],bool(r['proof'])):
                raise ValueError(n)
            rec.update(theorem_id=n,group=cases[n][0],cut=cases[n][1],model=key,
                       status='verified' if rec['solved'] else 'unknown')
    dump(dest/'trace.json',dict(schema=2,split='development',run_id=run.name,
        verifier=digest(ROOT/'mmverify.py'),seed=Observer.seed,records=Observer.records))
    dump(dest/'complete.json',{p.name:digest(p) for p in dest.iterdir()})
    print(dest)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('run')
    parser.add_argument('--full',action='store_true')
    args=parser.parse_args()
    if Path(args.run).name!=args.run or args.run=='..':parser.error('run ID required')
    replay(ROOT/'runs'/args.run,args.full)
