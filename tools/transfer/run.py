import os
os.environ['OPENBLAS_NUM_THREADS']=os.environ['MKL_NUM_THREADS']='1'
import numpy as np
from itertools import product
from pathlib import Path
import csv
HERE=Path(__file__).resolve().parent
SEEDS=(714,715,716,717,718)
KINDS=('linear','frozen','oja','feedback','backprop','shuffle')
def inputs(t,s,a,b):
    return np.stack(np.broadcast_arrays(t,s,a,b),axis=-1).astype(float)*2-1

def oracle(a,b,t):
    count=a.astype(int)@b.astype(int)
    return (count%2 if t else count>0).astype(int)

def sample(seed):
    rng=np.random.default_rng(seed)
    xs=[];ys=[];data=[]
    for i in range(96):
        n=4
        a,b=(rng.random((2,n,n))<rng.uniform(.2,.8)).astype(int)
        data.append([a,b])
        for t in (0,1):
            s=np.zeros((n,n),int)
            for k in range(n):
                xs.append(inputs(t,s,a[:,k,None],b[k]))
                s=oracle(a[:,:k+1],b[:k+1],t)
                ys.append(s)
    return np.vstack(xs).reshape(-1,4),np.vstack(ys).ravel(),np.array(data)

def design(x):
    return np.column_stack((x,np.ones(len(x))))

def train(seed,kind,x,y):
    rng=np.random.default_rng(seed)
    w=rng.normal(0,.35,(5,16));v=np.zeros(17);f=rng.choice([-1.,1.],16)
    if kind=='shuffle':y=np.random.default_rng(seed+100).permutation(y)
    if kind=='linear':w=np.eye(5,4);v=np.zeros(5)
    z=design(x)
    for epoch in range(20):
        for ids in np.array_split(rng.permutation(len(x)),48):
            u=z[ids];h=u@w
            if kind!='linear':h=np.tanh(h)
            r=design(h)
            err=(y[ids]-1/(1+np.exp(-np.clip(r@v,-40,40))))
            if kind in ('feedback','backprop','shuffle'):
                signal=v[:-1] if kind=='backprop' else f
                w+=.18*u.T@(err[:,None]*signal*(1-h*h))/len(ids)
            if kind=='oja':
                w+=.002*(u.T@h/len(ids)-w*(h*h).mean(0))
            v+=.4*r.T@err/len(ids)
    return w,v

states=np.array(list(product([0,1],repeat=4)))
def table(w,v):
    h=design(2*states-1)@w
    if len(v)!=5:h=np.tanh(h)
    return (design(h)@v>0).astype(int).reshape(2,2,2,2)

def compose(lut,a,b,t):
    s=np.zeros((len(a),len(b[0])),int)
    for k in range(len(b)):
        s=lut[t,s,a[:,k,None],b[k]]
    return s

def suites():
    rng=np.random.default_rng(202612)
    for family,n,depth in [('iid',4,2),('large',16,2),('chain',12,7),('perm',24,9),('diamond',16,2)]:
        for i in range(64):
            if family=='perm':
                mats=[np.eye(n,dtype=int)[rng.permutation(n)] for _ in range(depth)]
            elif family=='diamond':
                a,b=np.zeros((2,n,n),int)
                u,v,h,j=rng.choice(n,4,replace=False)
                a[u,[h,j]]=1;b[[h,j],v]=1
                mats=[a,b]
            else:
                mats=list((rng.random((depth,n,n))<(0.5 if n==4 else 1.65/n)).astype(int))
            yield family,i,mats

def fold(mats,t,lut=None):
    s=mats[0]
    for b in mats[1:]:
        s=oracle(s,b,t) if lut is None else compose(lut,s,b,t)
    return s

def run():
    x,y,data=sample(901)
    truth=np.array([int((s+a*b)%2 if t else (s or a*b)) for t,s,a,b in states]).reshape(2,2,2,2)
    assert np.array_equal(y,truth[tuple(((x+1)/2).astype(int).T)])
    assert len(np.unique(x,axis=0))==16
    tests=list(suites())
    trainkeys={m.tobytes() for m in data}
    assert not any(np.array(m).tobytes() in trainkeys for _,_,m in tests)
    rows=[];weights={};cache={}
    for seed in SEEDS:
        for kind in KINDS:
            w,v=train(seed,kind,x,y)
            weights[f'{kind}_{seed}_w']=w;weights[f'{kind}_{seed}_v']=v
            lut=table(w,v)
            key=lut.tobytes()
            if key not in cache:
                scores={}
                for family,i,mats in tests:
                    for t in (0,1):
                        z=fold(mats,t,lut);target=fold(mats,t)
                        scores.setdefault(family,[]).append(int(np.array_equal(z,target)))
                cache[key]=[sum(val) for val in scores.values()]
            rows.append([kind,seed,int((lut==truth).sum()),*cache[key]])
    with (HERE/'scores.csv').open('w',newline='') as out:
        f=csv.writer(out);f.writerow(['model','seed','states16','iid128','large128','chain128','perm128','diamond128']);f.writerows(rows)
    np.savez_compressed(HERE/'weights.npz',**weights)
    for k in KINDS:print(k,[r[2] for r in rows if r[0]==k],np.mean([r[3:] for r in rows if r[0]==k],0))
if __name__=='__main__':run()
