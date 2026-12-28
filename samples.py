"""Versioned ordinal comparisons. A stored vector is preferred minus alternative."""
import hashlib,json
from collections import Counter
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def dump(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')

def groups(x,split_seed,percent):
    votes=Counter()
    for row in x:
        key=tuple(map(int,row))
        votes[key]+=1
    train=[];dev=[];details=[];mixed=ties=0
    for key in sorted(votes):
        if not any(key):continue
        neg=tuple(-i for i in key)
        canon=min(key,neg)
        if key!=canon and votes[canon]:continue
        a=votes[canon];b=votes[tuple(-i for i in canon)]
        if a and b:mixed+=a+b
        if a==b:ties+=1
        h=hashlib.sha256(str((split_seed,canon)).encode()).hexdigest()
        split='dev' if int(h,16)%100<percent else 'train'
        details.append(dict(group=h,canonical=canon,positive=a,negative=b,partition=split))
        if a!=b:
            dest=dev if split=='dev' else train
            dest.append(canon if a>b else tuple(-i for i in canon))
    stats=dict(rows=len(x),distinct=len(votes),zero=votes[(0,)*19],opposite_rows=mixed,
               opposite_groups=sum(bool(v['positive'] and v['negative']) for v in details),
               tied_groups=ties,groups=len(details),train=len(train),dev=len(dev),
               inactive=np.where(np.all(x==0,axis=0))[0].tolist())
    return np.asarray(train,float),np.asarray(dev,float),stats,details

def prepare(cfg):
    arrays=[]
    if len(set(cfg['sources']))!=len(cfg['sources']):raise ValueError('duplicate source')
    for name in cfg['sources']:
        if Path(name).name!=name or not name.endswith('.npy'):raise ValueError(name)
        a=np.load(DATA/name,allow_pickle=False)
        if a.ndim!=2 or a.shape[1]!=19 or not np.isfinite(a).all() or not np.equal(a,np.floor(a)).all():
            raise ValueError('Invalid feature differences: '+name)
        arrays.append(a)
    x=np.vstack(arrays)
    train,dev,stats,details=groups(x,cfg['split_seed'],cfg['validation_percent'])
    if len(train)<cfg['batches'] or not len(dev):raise ValueError('Empty or insufficient partition')
    return x,train,dev,stats,details
