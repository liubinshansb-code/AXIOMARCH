"""Freeze source choices in a file before target evaluation."""
from bench import *
from learner import prepare
import first_attempt,json,hashlib
TASKS=('graph','or','majority','xor','asym','negative')
def main():
    rows=[]
    for task in TASKS:
        for seed in SEEDS:
            x,y,p=source(task,seed)
            z,t=prepare(x,y)
            assert len(z)==64
            options=circuit(x,y)
            for name in ('original','linear','quadratic','frozen','partial','symmetry','signed'):
                if name=='original':
                    a=first_attempt.fit(x,y,seed)
                elif name in ('symmetry','signed'):
                    from symmetry import discover
                    groups=discover(z,t,name=='signed')
                    a=fit(z,t,seed,quadratic=True,groups=groups)
                else:
                    keep=np.ones(len(z),bool)
                    if name=='partial':
                        keep[np.random.default_rng(seed+927).choice(len(z),12,replace=False)]=False
                    a=fit(z[keep],t[keep],seed,freeze=name=='frozen',quadratic=name!='linear')
                rows.append(dict(task=task,seed=seed,model=name,order=p.tolist(),
                    circuit=[list(s) for s in options],subset=None if a is None else list(a[0]),
                    weights=None if a is None else a[1].tolist()))
    path=HERE/'source.json'
    path.write_text(json.dumps(rows,indent=1))
    print(hashlib.sha256(path.read_bytes()).hexdigest())
if __name__=='__main__':main()
