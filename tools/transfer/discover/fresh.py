"""Fresh event and outer functions. Source-only search then frozen target transfer."""
from bench import *
from learner import essential,features
import json
def maximum(z,y):
    active={i for i in range(z.shape[1]) if essential(z,(i,),y)}
    options=[g for g in circuit(z,y) if set(g)<active]
    if not options:return []
    width=max(map(len,options))
    return [g for g in options if len(g)==width]
def draw(r,k):
    bits=np.arange(2**k)
    while True:
        t=r.integers(2,size=len(bits))
        if all(np.any(t!=t[bits^(1<<i)]) for i in range(k)):return t
def main():
    records=[];weights={}
    for i in range(100):
        rng=np.random.default_rng(90000+i)
        rule=draw(rng,4);outer=draw(rng,3)
        p=rng.permutation(7)
        x=np.array(list(product([0,1],repeat=7)))
        y=outer[x[:,0]*4+x[:,1]*2+rule[x[:,2:6]@[8,4,2,1]]]
        z=x[:,p];groups=maximum(z,y)
        chosen=fit(z,y,714,quadratic=True,groups=groups)
        if chosen is not None:weights[str(i)]=chosen[1]
        records.append(dict(number=i,rule=rule.tolist(),outer=outer.tolist(),order=p.tolist(),
                            groups=groups,selected=None if chosen is None else chosen[0]))
    np.savez_compressed(HERE/'fresh.npz',**weights)
    (HERE/'fresh.json').write_text(json.dumps(records))
def test():
    out=[]
    with np.load(HERE/'fresh.npz') as weights:
        for record in json.loads((HERE/'fresh.json').read_text()):
            i=record['number'];p=np.array(record['order']);rule=np.array(record['rule'])
            target=lambda x:rule[x[...,2:6]@[8,4,2,1]]
            ok=lambda g:sorted(p[g].tolist())==[2,3,4,5]
            groups=record['groups']
            unique=len(groups)==1 and ok(groups[0])
            group=record['selected']
            match=score=0
            if group is not None:
                w=weights[str(i)]
                encode=lambda x:predict(x.reshape(-1,7)[:,p],w).reshape(x.shape[:-1])
                grid=np.array(list(product([0,1],repeat=7)))
                labels=target(grid)
                rng=np.random.default_rng(43000+i)
                a=[rng.choice(np.flatnonzero(labels==b)) for b in (0,1)]
                bit=encode(grid[a])
                read=lambda x:abs(encode(x)[...,None]-bit).argmin(axis=-1)
                match=int(np.array_equal(read(grid),labels))
                # Transfer to longest consecutive run of hits, 64 streams per source.
                batch=rng.integers(2,size=(64,31,7))
                def longest(v):
                    s=np.zeros(len(v),int);best=s.copy()
                    for col in v.T:
                        s=(s+1)*col;best=np.maximum(best,s)
                    return best
                score=int(np.sum(longest(read(batch))==longest(target(batch))))
            out.append([i,int(unique),int(group is not None),int(group is not None and ok(group)),match,score])
    with (HERE/'fresh.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow('id unique selected correct_group exact_bit longest64'.split());writer.writerows(out)
    print('fresh',np.sum(np.array(out)[:,1:],axis=0))
if __name__=='__main__':main();test()
