"""Source-only learner. All columns are anonymous. No target data or role indices."""
import numpy as np
from itertools import combinations

def masks(n):
    return [s for k in range(2,n) for s in combinations(range(n),k)]

def code(x):
    return x@(1<<np.arange(x.shape[1]))

def prepare(x,y):
    # Balance observed states, preserving the empirical probability of each label.
    z,inv=np.unique(x,axis=0,return_inverse=True)
    inv=inv.ravel()
    return z,np.bincount(inv,weights=y)/np.bincount(inv)

def essential(z,s,h):
    # Every selected variable must affect the encoding in at least one matched pair.
    for j in s:
        if len(np.unique(np.column_stack((np.delete(z,j,axis=1),h)),axis=0))==len(np.unique(np.delete(z,j,axis=1),axis=0)):
            return False
    return True

def valid(z,y,s,h):
    if len(np.unique(h))!=2 or not essential(z,s,h):return False
    rest=np.delete(z,s,axis=1)
    ids=2*code(rest)+h
    counts=np.bincount(ids)
    ok=np.bincount(ids,weights=y)
    return bool(np.all((ok==0)|(ok==counts)))

def circuit(x,y):
    z,t=prepare(x,y)
    if len(z)!=2**z.shape[1] or not np.isin(t,[0,1]).all():return []
    ans=[]
    for s in masks(z.shape[1]):
        mat=np.zeros((2**len(s),2**(z.shape[1]-len(s))),int)
        mat[code(z[:,s]),code(np.delete(z,s,axis=1))]=t
        _,labels=np.unique(mat,axis=0,return_inverse=True)
        if labels.max()==1 and essential(z,s,labels.ravel()[code(z[:,s])]):ans.append(s)
    return ans

def features(z,quadratic):
    r=2*z-1
    cols=[r]
    if quadratic:cols.append(np.stack([r[:,i]*r[:,j] for i,j in combinations(range(z.shape[1]),2)],axis=1))
    return np.column_stack(cols+[np.ones(len(z))])

def fit(x,y,seed,freeze=False,quadratic=False,groups=None):
    z,t=prepare(x,y)
    n=z.shape[1]
    subsets=masks(n) if groups is None else groups
    if not subsets:return None
    rng=np.random.default_rng(seed)
    mask=np.array([[int(j in s) for j in range(n)]+[1] for s in subsets])
    if quadratic:
        mask=np.column_stack((mask[:,:-1],np.stack([mask[:,i]*mask[:,j] for i,j in combinations(range(n),2)],axis=1),mask[:,-1]))
    u=features(z,quadratic)
    # Each candidate has one trainable scalar neuron and its own conditional
    # readout. A readout can see only the complement and that neuron's output.
    w=rng.normal(0,.35,mask.shape)*mask
    initial=w.copy()
    ctx=np.array([code(np.delete(z,s,axis=1)) for s in subsets])
    idx=ctx+np.arange(len(subsets))[:,None]*len(z)
    total=len(subsets)*len(z)
    count=np.maximum(1,np.bincount(idx.ravel(),minlength=total))
    a=np.zeros(total);b=np.zeros(total)
    for step in range(320):
        h=np.tanh(w@u.T)
        err=t-1/(1+np.exp(-a[idx]-b[idx]*h))
        if not freeze:
            w+=.65*mask*((err*b[idx]*(1-h*h))@u)/len(z)
        a+=.7*np.bincount(idx.ravel(),weights=err.ravel(),minlength=total)/count
        b+=.7*np.bincount(idx.ravel(),weights=(err*h).ravel(),minlength=total)/count
    h=np.tanh(w@u.T)
    candidates=[]
    for i,s in enumerate(subsets):
        bit=(h[i]>0).astype(int)
        logits=a[idx[i]]+b[idx[i]]*(2*bit-1)
        if valid(z,t,s,bit) and np.array_equal(logits>0,t):
            candidates.append((len(s),-float(np.min(abs(h[i]))),s,i))
    if not candidates:return None
    _,_,s,i=min(candidates)
    return s,w[i],initial[i],len(candidates)

def predict(x,w):
    return ((features(x,len(w)>x.shape[1]+1)@w)>0).astype(int)
