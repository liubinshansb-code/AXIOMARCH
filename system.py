"""CLI for reproducible training and development replay."""
import os
os.environ['OPENBLAS_NUM_THREADS']=os.environ['MKL_NUM_THREADS']='1'
import argparse,datetime,sys,json,platform,uuid
from samples import ROOT,DATA,prepare,dump,digest
import numpy as np
from ranker import train

def unique():
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:6]

def fingerprint():
    return {p.relative_to(ROOT).as_posix():digest(p) for p in sorted([*ROOT.glob('*.py'),*DATA.iterdir()]) if p.is_file() and not p.name.startswith('test_')}

def checked(run):
    manifest=json.loads((run/'manifest.json').read_text())
    for name,value in manifest['files'].items():
        if digest(run/name)!=value:raise ValueError('Run file changed: '+name)
    for name,value in manifest['inputs'].items():
        if digest(ROOT/name)!=value:raise ValueError('Source changed: '+name)
    if {p.name for p in run.glob('model_*.npz')}!={k for k in manifest['files'] if k.endswith('.npz')}:
        raise ValueError('Checkpoint list changed')
    return json.loads((run/'config.json').read_text())

def fit(cfg,recipe):
    raw,x,dev,stats,details=prepare(cfg)
    inputs=fingerprint()
    folder=ROOT/'runs'/unique();folder.mkdir(parents=True)
    dump(folder/'config.json',cfg);dump(folder/'groups.json',details);dump(folder/'audit.json',stats)
    if recipe=='legacy':x,dev=raw,None
    if recipe=='frequency':
        retained={tuple(g['canonical']) for g in details if g['partition']=='train'}
        x=np.array([row for row in raw if min(tuple(row),tuple(-row)) in retained])
    history=[]
    for seed in cfg['seeds']:
        model,log=train(cfg,seed,x,dev)
        np.savez_compressed(folder/f'model_{seed}.npz',**model)
        history.extend(log)
        print(seed,[(r['kind'],round(r.get('dev',r['train']),4)) for r in log[-3:]])
    dump(folder/'epochs.json',history)
    if inputs!=fingerprint():raise RuntimeError('Training inputs changed during run')
    dump(folder/'manifest.json',dict(recipe=recipe,python=platform.python_version(),
         numpy=np.__version__,samples=len(x),inputs=inputs,
         files={p.name:digest(p) for p in folder.iterdir() if p.is_file()}))
    print('run',folder.name,flush=True)
    return folder

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['audit','train','evaluate','run'])
    parser.add_argument('--recipe',choices=['grouped','legacy','frequency'],default='grouped')
    parser.add_argument('--config',type=str,default=str(ROOT/'config.json'))
    parser.add_argument('--id')
    parser.add_argument('--full',action='store_true')
    args=parser.parse_args()
    if args.action=='evaluate':
        if not args.id or os.path.basename(args.id)!=args.id or args.id in ('.','..'):parser.error('specify --id RUN')
        folder=ROOT/'runs'/args.id
    else:
        cfg=json.loads(open(args.config,encoding='utf-8-sig').read())
        if cfg['version']!=1 or not cfg['seeds'] or len(set(cfg['seeds']))!=len(cfg['seeds']):raise ValueError('Invalid config')
        if min(cfg[k] for k in ('epochs','batches','search_budget'))<1:raise ValueError('Invalid budget')
        if args.action=='audit':print(json.dumps(prepare(cfg)[3],indent=2));return
        folder=fit(cfg,args.recipe)
        if args.action=='train':return
    cfg=checked(folder)
    from evaluation import evaluate
    target=folder/('eval-'+unique());target.mkdir()
    evaluate(folder,target,cfg,args.full)
    checked(folder)
    dump(target/'complete.json',{p.name:digest(p) for p in target.iterdir() if p.is_file()})
    print(target)
if __name__=='__main__':main()
