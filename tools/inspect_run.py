"""Read-only Chinese console. Local model selects a view, never supplies facts."""
from pathlib import Path
import argparse,json,hashlib,re,urllib.request
ROOT=Path(__file__).resolve().parents[1]
RUN=None
VIEWS={'summary':'成绩','compare':'路径差异','proof':'证明','units':'神经元','course':'复习清单'}

def load(folder):
    hashes=json.loads((folder/'complete.json').read_text('utf8'))
    def read(name):
        data=(folder/name).read_bytes()
        if hashlib.sha256(data).hexdigest()!=hashes[name]:raise ValueError(name+' 校验失败')
        return json.loads(data)
    trace=read('trace.json')
    if trace['schema']!=2 or trace['split']!='development' or trace['run_id']!=folder.parent.name:
        raise ValueError('仅支持开发回放 v2')
    records={}
    for row in trace['records']:
        records.setdefault(row['theorem_id'],{})[row['kind']]=row
    return records,read('proofs.json'),read('metrics.json')

def route(question):
    schema={'type':'object','properties':{'view':{'type':'string','enum':list(VIEWS)}},
            'required':['view'],'additionalProperties':False}
    body=dict(model='qwen3:4b',think=False,stream=False,format=schema,
        options={'temperature':0,'num_predict':48,'num_ctx':2048},keep_alive='2m',
        prompt='只输出 JSON，view 选择以下英文值之一。summary 表示统计解题数量或总成绩；units 表示神经元、贡献、打分；proof 表示出示证明证书；compare 表示两种搜索方法何处分歧；course 表示复习题目清单。查询：'+question[:512])
    req=urllib.request.Request('http://127.0.0.1:11434/api/generate',
            json.dumps(body).encode(),{'Content-Type':'application/json'})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req,timeout=45) as resp:
        key=json.loads(json.load(resp)['response'])['view']
    if key not in VIEWS:raise ValueError('视图无效')
    return key

def explain(data,q,online=False):
    cases,proofs,metrics=data
    ids=[n for n in cases if re.search(r'(?<![A-Za-z0-9_.-])'+re.escape(n)+r'(?![A-Za-z0-9_.-])',q)]
    key=next((k for k,v in VIEWS.items() if q.strip() in (k,v)),None)
    source='本地规则'
    if not key:
        key=next((k for k,pat in [
            ('units','神经元|激活|打分|排序'),('course','复习|课程|练习|题号清单'),
            ('summary','多少道|多少题|几道|总成绩|通过率|正确率'),
            ('compare','分叉|差异|比较|路径|不同'),('proof','证明|证书')] if re.search(pat,q)),None)
    if online and not key:
        try:
            key=route(q)
            source='Qwen 本地分类'
        except (OSError,ValueError,KeyError,TypeError):
            source='Qwen 不可用，已切换本地规则'
    if not key:
        key=next((k for k,pat in [('units','神经|激活|打分|排序'),('course','复习|课程|练习'),
            ('compare','分叉|差异|比较|路径|不同'),('proof','证明|证书|推理')] if re.search(pat,q)),
            'compare' if ids else 'summary')
    lines=[f'开发回放 · {source} · {VIEWS[key]}']
    local=next(iter(cases.values()))['local']['model']
    if key=='summary':
        lines.append(f"共 {len(cases)} 题，全部分支合计通过 {metrics['verified']} 条证明核验。")
        for name,(ok,steps,gain,lost) in metrics['models'].items():
            lines.append(f'{name:12} 通过 {ok:3}  展开 {steps:4}  相对 007M 新增 {gain}  回退 {lost}')
        lines.append('开发集结果不能代替盲测。输入「复习清单」查看题号。')
    elif key=='course':
        for label,a,b in [('优先检查回退',True,False),('复盘新增',False,True),('共同未解',False,False),('共同通过',True,True)]:
            names=[n for n,d in cases.items() if (d['007M']['solved'],d['local']['solved'])==(a,b)]
            lines.append(f'{label}（{len(names)}） '+(' '.join(names) or '无'))
        lines.append(f'对照 007M 与 {local}。仅供开发复盘，禁止回灌训练。')
    elif len(ids)!=1:
        lines.append('请指定一个开发题号，例如「比较 simp11 的搜索路径」。可输入「复习清单」查题号。')
    else:
        n=ids[0]
        a,b=cases[n]['007M'],cases[n]['local']
        lines.append(n+'  '+a['statement'])
        for r in (a,b):
            lines.append('{}  {}，展开 {}/{} 步'.format(r['model'],'证明已核验' if r['solved'] else '未找到证明，结论未知',len(r['expanded']),r['budget']))
        if key=='compare':
            x,y=a['expanded'],b['expanded']
            i=next((i for i,(u,v) in enumerate(zip(x,y)) if u!=v),min(len(x),len(y)))
            lines.append(f'前 {i} 步相同。')
            if x!=y:
                for r in (a,b):
                    lines.append(r['model']+'  '+(r['expanded'][i] if i<len(r['expanded']) else '已停止'))
        elif key=='proof':
            for r in (a,b):
                pf=proofs[n][r['model']]['proof']
                if not pf:continue
                lines.append(r['model']+' 的证明依赖（按搜索记录排列）')
                for e in r['actions']:
                    if e['matches_proof_edge']:
                        lines.append('  '+str(e['rule'])+'  '+'，'.join(e['children'])+' ⇒ '+e['parent'])
                lines.append('Metamath 证书  '+' '.join(pf))
        else:
            choices={c['goal']:c for batch in b['batches'] for c in batch['candidates']}
            c=next((choices[h] for h in b['expanded'][1:] if h in choices),None)
            if not c:lines.append('没有已展开的神经排序候选。')
            else:
                lines.append('首个实际展开的排序候选  '+c['goal'])
                lines.append('基础分 {:.4f}，调整后 {:.4f}，越小越优先。'.format(c['base'],c['priority']))
                for j,h,t in c['top']:lines.append(f'单元 {j:3}  激活 {h:+.4f}  对 tanh 前加权和的贡献 {t:+.5f}')
                lines.append('仅列绝对贡献最大的五个单元。单次打分无法确定神经元的数学含义。')
    return '\n'.join(lines)

def experiments():
    import csv
    path=ROOT/'reports'/'排序实验.csv'
    if not path.exists():return '请先运行 python tools/ranking_report.py'
    with path.open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    lines=['固定开发对照 · 260 题 · 007M 通过 147 题 · 每题最多 12 次展开',
           '以下按种子 714、715、716 展示通过数。普通查询仍展示原始网络。']
    for name in dict.fromkeys(r['方案'] for r in rows):
        lines.append(name)
        for kind in ('local','frozen','mlp'):
            group=[r for r in rows if r['方案']==name and r['模型'].endswith('_'+kind)]
            lines.append('  '+kind+'  '+' / '.join(r['通过'] for r in group)+'   回退 '+' / '.join(r['回退'] for r in group))
    return '\n'.join(lines)

def discovery():
    import csv
    root=ROOT/'tools'/'transfer'/'discover'
    out=['自主分组 · 合成布尔任务 · 与证明题成绩分开统计']
    for label,name in [('开发','multi'),('复测','replication')]:
        with (root/(name+'.csv')).open(encoding='utf8') as f:
            rows=list(csv.DictReader(f))
        for n in ('1','3'):
            group=[r for r in rows if r['environments']==n]
            counts=[sum(int(r[k]) for r in group) for k in ('correct_group','exact_bit','longest64')]
            out.append(f'{label} {n} 个环境  分组 {counts[0]}/{len(group)}  编码 {counts[1]}/{len(group)}  最长连续段 {counts[2]}/{64*len(group)}')
    out.append('先由程序分解完整真值表，再训练神经网络。纯门控对照及失败记录见实验报告。')
    return '\n'.join(out)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('question',nargs='?')
    p.add_argument('--qwen',action='store_true')
    p.add_argument('--run',default=RUN)
    args=p.parse_args()
    if args.question in ('自主分组','排序实验'):
        print(discovery() if args.question=='自主分组' else experiments())
        return
    if not args.run:
        ready=sorted((ROOT/'runs').glob('*/audit-*/complete.json'))
        if not ready:p.error('请先运行 python mathai.py demo')
        args.run=ready[-1].parents[1].name
    if Path(args.run).name!=args.run or args.run=='..':p.error('需要运行编号')
    folders=sorted((ROOT/'runs'/args.run).glob('audit-*/complete.json'))
    if not folders:p.error('请先运行 python tools/replay.py '+args.run)
    # Prefer the largest completed suite, then the newest run of that size.
    folder=max((f.parent for f in folders),key=lambda d:(
        json.loads((d/'metrics.json').read_text('utf8'))['questions'],d.name))
    print(folder.name)
    data=load(folder)
    print(f"已加载 {len(data[0])} 道开发题。")
    if args.question:
        print(discovery() if args.question=='自主分组' else experiments() if args.question=='排序实验' else explain(data,args.question,args.qwen))
        return
    print('输入「自主分组」「排序实验」「成绩」「复习清单」「比较 simp11」「simp11 的神经元」「证明 simp11」。输入 q 退出。')
    while True:
        try:q=input('查询 > ').strip()
        except (EOFError,KeyboardInterrupt):break
        if q in ('q','退出'):break
        print(discovery() if q=='自主分组' else experiments() if q=='排序实验' else explain(data,q,args.qwen))
if __name__=='__main__':main()
