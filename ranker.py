"""Local hidden plasticity, a paired frozen encoder and a parameter-matched MLP."""
import numpy as np

def encode(x,w,g,q):
    u=x@w
    h=np.tanh(u*g).reshape(len(x),-1,16)
    return np.tanh((u-np.einsum('bgi,gij->bgj',h,q).reshape(u.shape))*g)

def score(model,x,kind):
    z=x/model['scale']
    if kind=='local':return np.tanh(encode(z,model['input'],model['gain'],model['lateral'])@model['out'])
    if kind=='frozen':return np.tanh(np.tanh(z@model['initial'])@model['frozen_out'])
    if kind=='mlp':return np.tanh(np.tanh(z@model['mlp_input'])@model['mlp_out'])
    raise ValueError(kind)

def train(cfg,seed,x,dev):
    scale=x.std(0)+1
    z0=x/scale
    d=cfg['width']
    if d<16 or d%16:raise ValueError('width must be a positive multiple of 16')
    rng=np.random.default_rng(seed)
    w=rng.normal(0,.45,(19,d));initial=w.copy()
    g=np.ones(d);q=np.zeros((d//16,16,16));v=np.zeros(d);frozen=np.zeros(d)
    i,j=np.indices((16,16));mask=(np.minimum((i-j)%16,(j-i)%16)<=4)&(i!=j)
    k=d*5//4
    a=rng.normal(0,.45,(19,k));b=np.zeros(k)
    rate=cfg['readout_rate'];history=[]
    for epoch in range(cfg['epochs']):
        for ids in np.array_split(rng.permutation(len(x)),cfg['batches']):
            z=z0[ids];z=np.vstack([z,-z]);y=np.repeat([1.,-1.],len(ids))
            h=encode(z,w,g,q)
            err=y-np.tanh(h@v)
            v+=rate*(h.T@err)/d
            w+=cfg['input_rate']*(z.T@h/len(z)-w*(h*h).mean(0))
            g=np.clip(g*np.exp(cfg['gain_rate']*(cfg['variance_target']-h.var(0))),.25,4)
            c=(h-h.mean(0)).reshape(len(z),-1,16)
            q=np.clip(q+cfg['inhibition_rate']*mask*np.einsum('bgi,bgj->gij',c,c)/len(z),0,.3)
            r=np.tanh(z@initial)
            frozen+=rate*(r.T@(y-np.tanh(r@frozen)))/d
            u=np.tanh(z@a);e=y-np.tanh(u@b)
            a+=rate/k*z.T@((1-u*u)*e[:,None]*b)
            b+=rate/k*(u.T@e)
        model=dict(input=w,gain=g,lateral=q,out=v,initial=initial,frozen_out=frozen,
                   mlp_input=a,mlp_out=b,scale=scale)
        if not all(np.isfinite(t).all() for t in model.values()):raise FloatingPointError(epoch)
        for kind in ('local','frozen','mlp'):
            row=dict(epoch=epoch+1,seed=seed,kind=kind,train=float((score(model,x,kind)>0).mean()))
            if dev is not None:row['dev']=float((score(model,dev,kind)>0).mean())
            history.append(row)
    return model,history
