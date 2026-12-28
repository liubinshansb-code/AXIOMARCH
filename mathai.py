"""Standalone CLI. Models and runs are always resolved relative to this repository."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from system import ROOT,DATA,checked,fit,unique,dump,np

DISCOVERY=ROOT/'tools'/'transfer'/'discover'
sys.path.insert(0,str(DISCOVERY))


def discover(data):
    from multi import identify,student,infer
    if not isinstance(data,dict):raise ValueError('Expected JSON object.')
    x=np.asarray(data['inputs'])
    y=np.asarray(data['outputs'])
    if x.ndim!=2 or not 3<=x.shape[1]<=8 or len(x)!=2**x.shape[1]:
        raise ValueError('Provide a complete table with 3 to 8 columns.')
    if y.ndim!=2 or not 1<=len(y)<=16 or y.shape[1]!=len(x):
        raise ValueError('Provide one output vector per environment.')
    if not all(np.isin(a,[0,1]).all() for a in (x,y)) or len(np.unique(x,axis=0))!=len(x):
        raise ValueError('Expected distinct binary inputs and binary labels.')
    x,y=x.astype(int),y.astype(int)
    groups=identify(x,y)
    result={'status':'undetermined','candidates':groups}
    if len(groups)!=1:
        return result
    group=groups[0]
    w,v=student(x,y[0],group,714)
    bit=infer(x,group,w,v)
    context=np.column_stack((bit,np.delete(x,group,axis=1)))
    if len(np.unique(context,axis=0))!=len(np.unique(np.column_stack((context,y.T)),axis=0)):
        result['status']='inconsistent'
        return result
    result.update(status='consistent',columns=group,encoding=bit.tolist(),
                  hidden=w.tolist(),readout=v.tolist())
    return result


def latest(name):
    if not name:
        choices=sorted((ROOT/'runs').glob('*/manifest.json'))
        if not choices:raise ValueError('Run python mathai.py demo first.')
        name=choices[-1].parent.name
    if not name or Path(name).name!=name or name in ('.','..'):
        raise ValueError('Invalid run ID.')
    run=ROOT/'runs'/name
    checked(run)
    return run


def solve(a):
    from evaluation import Solver,p,verify
    if a.label:
        spec=next((v for v in p.read('development').values() if a.label in v['cases']),None)
        if spec is None:raise ValueError('Unknown development label.')
        cut=spec['cut']
        g=tuple(p.A[a.label][3])
        labels=list(p.A)
        end=labels.index(a.label)
        available=set(labels[:end])
    else:
        g=tuple(a.statement.split())
        if not 2<=len(g)<=100 or g[0]!='|-' or '$' in a.statement:
            raise ValueError('Expected a tokenized Metamath assertion beginning with |-.')
        cut=len(p.P)
        available=set(p.A)
    m=Solver(cut,p.read('active')+p.read('lemmas'))
    if a.label:m.grow(labels[labels.index(p.P[cut]):end])
    m.w=np.load(DATA/'coordinate.npy')
    m.kind=a.model
    if a.model!='007M':
        run=latest(a.run)
        with np.load(run/f'model_{a.seed}.npz',allow_pickle=False) as f:m.model=dict(f)
    if not a.label and not m.parse('wff',g[1:]):
        raise ValueError('Unsupported syntax. Separate Metamath tokens with spaces.')
    m.index();m.cache={}
    r=m.dual(g,a.budget,61)
    if r['proof']:
        if any(p.db.labels[t][0]!='$f' and t not in available for t in r['proof']):
            raise ValueError('Out-of-scope proof')
        verify(['userResult $p '+' '.join(g)+' $= '+' '.join(r['proof'])+' $.'])
    return dict(status='verified' if r['proof'] else 'unknown',model=a.model,
                budget=a.budget,scope='development' if a.label else 'full-library',result=r)


def cli():
    p=argparse.ArgumentParser(description='AXIOMARCH | formal proof search and Boolean discovery')
    commands=p.add_subparsers(dest='cmd',required=True)
    for name in ('demo','train','replay','compare'):
        q=commands.add_parser(name)
        if name!='train':q.add_argument('--full',action='store_true')
        if name in ('replay','compare'):q.add_argument('--run')
        if name=='compare':q.add_argument('mode',choices=('siblings','residual'))
    q=commands.add_parser('inspect')
    q.add_argument('question',nargs='?')
    q.add_argument('--run')
    q.add_argument('--qwen',action='store_true')
    q=commands.add_parser('solve')
    src=q.add_mutually_exclusive_group(required=True)
    src.add_argument('--label')
    src.add_argument('--statement')
    q.add_argument('--model',choices=('007M','local','frozen','mlp'),default='007M')
    q.add_argument('--run')
    q.add_argument('--seed',type=int,default=714)
    q.add_argument('--budget',type=int,default=12)
    q=commands.add_parser('discover')
    q.add_argument('file',type=Path)
    commands.add_parser('transfer')
    a=p.parse_args()
    def call(script,*args):
        subprocess.run([sys.executable,'-B','-X','utf8',str(ROOT/script),*args],check=True,cwd=ROOT)
    if a.cmd in ('solve','discover'):
        if a.cmd=='solve':
            if not 1<=a.budget<=1000:p.error('Budget must be between 1 and 1000.')
            obj=solve(a)
        else:obj=discover(json.loads(a.file.read_text('utf-8-sig')))
        folder=ROOT/'runs'/('query-'+unique())
        folder.mkdir(parents=True)
        dump(folder/'result.json',obj)
        print(json.dumps({k:v for k,v in obj.items() if k not in ('hidden','readout','encoding')},ensure_ascii=False))
        print(folder/'result.json')
    elif a.cmd=='transfer':call(DISCOVERY/'multi.py')
    elif a.cmd=='inspect':
        call('tools/inspect_run.py',*([a.question] if a.question else []),
             *(['--run',a.run] if a.run else []),*(['--qwen'] if a.qwen else []))
    else:
        if a.cmd in ('demo','train'):
            run=fit(json.loads((ROOT/'config.json').read_text()),'frequency')
            if a.cmd=='train':return
        else:run=latest(a.run)
        flags=['--full'] if a.full else []
        if a.cmd=='compare':call('tools/experiment.py',a.mode,run.name,*flags)
        else:call('tools/replay.py',run.name,*flags)


if __name__=='__main__':
    try:cli()
    except (ValueError,OSError,KeyError,subprocess.CalledProcessError) as e:
        sys.exit(f'AXIOMARCH: {e}')
