import json, gzip, sys, itertools
from collections import Counter, defaultdict
from pathlib import Path
from functools import lru_cache
from heapq import heappop, heappush
import numpy as np
from features import phi
import mmverify as mm
DATA = Path(__file__).resolve().parent / 'data'

def read(name):
    return json.loads((DATA / (name + '.json')).read_text(encoding='utf8'))

@lru_cache(1)
def history():
    with gzip.open(DATA / 'trace.json.gz', 'rt') as f:
        return [(i, tuple(g), n, tuple(((v, tuple(x)) for v, x in mis))) for i, g, n, mis in json.load(f)]
mm.verbosity = 0
mm.logfile = sys.stderr

class Frames(mm.FrameStack):

    def pop(self):
        if len(self) > 1:
            return super().pop()

class DB(mm.MM):

    def read_p_stmt(self, toks):
        s, p = super().read_p_stmt(toks)
        self.deps.append(p[1:p.index(')')])
        return (s, p)
db = DB('skip', None)
db.fs = Frames()
db.deps = []
with open(DATA / 'train.mm', encoding='utf8') as f:
    db.read(mm.Toks(f))
A = {n: a for n, (kind, a) in db.labels.items() if kind in ('$p', '$a')}
P = [n for n in A if db.labels[n][0] == '$p']
variables = {v: t for t, v in db.fs[0].f}

def shape(s):
    return tuple(('@' + variables[x] if x in variables else x for x in s))

def features(s):
    z = shape(s)
    return (z[:2], z[-2:], z[:4], z[-4:], z[:6] + z[-3:], tuple((x for x in z if x in ('->', '<->', '=', 'e.', '/\\', '\\/')))[:4])

def sub(p, d):
    return tuple((y for x in p for y in d.get(x, (x,))))

def balanced(x):
    k = 0
    for t in x:
        k += (t == '(') - (t == ')')
        if k < 0:
            return False
    return k == 0

def match(p, x, vs, d):
    if not p:
        if not x:
            yield d
        return
    if len(x) < len(p):
        return
    v = p[0]
    if v in vs and v not in d:
        ends = [len(x)] if len(p) == 1 else range(1, len(x) - len(p) + 2)
        for j in ends:
            if len(p) > 1 and p[1] not in vs and (x[j] != p[1]):
                continue
            if balanced(x[:j]):
                yield from match(p[1:], x[j:], vs, {**d, v: x[:j]})
    else:
        a = d.get(v, (v,))
        if x[:len(a)] == a:
            yield from match(p[1:], x[len(a):], vs, d)

def spec(n):
    dv, f, e, s = A[n]
    vs = frozenset((v for t, v in f))
    return (n, f, e, tuple(s), vs, set(s) - vs)

class Search:

    def __init__(self, cut, learn=True):
        names = list(A)[:list(A).index(P[cut])] if cut < len(P) else list(A)
        self.syn = defaultdict(list)
        self.rules = {}
        self.direct = defaultdict(list)
        self.facts = defaultdict(list)
        for n in names:
            dv, f, e, s = A[n]
            if dv:
                continue
            a = spec(n)
            if s[0] != '|-':
                self.syn[s[0]].append(a)
            elif e:
                self.rules[n] = a
            else:
                self.direct[s[1]].append(a)
                self.facts[s[1]].append(tuple(s))
        self.count = defaultdict(Counter)
        self.templates = defaultdict(list)
        if learn:
            for i, g, n, mis in history():
                if i >= cut:
                    break
                if n not in self.rules:
                    continue
                for j, k in enumerate(features(g)):
                    self.count[j, k][n] += 1
                if mis:
                    self.templates[shape(g)].append((g, n, mis))
        self.learn = learn

    @lru_cache(75000)
    def parse(self, t, x):
        if len(x) == 1 and variables.get(x[0]) == t:
            return (db.fs.lookup_f(x[0]),)
        if not balanced(x):
            return
        tokens = set(x)
        for n, f, e, s, vs, need in self.syn[t]:
            if len(s) > len(x) + 1 or not need.issubset(tokens | {t}):
                continue
            for d in match(s[1:], x, vs, {}):
                z = self.args(f, d)
                if z is not None:
                    return (*z, n)

    def args(self, f, d):
        pf = []
        for t, v in f:
            if v not in d:
                return
            y = self.parse(t, d[v])
            if not y:
                return
            pf.extend(y)
        return tuple(pf)

    @lru_cache(60000)
    def directproof(self, g):
        tokens = set(g)
        for a in (g[1], *variables):
            for n, f, e, s, vs, need in self.direct.get(a, ()):
                if len(s) > len(g) or not need <= tokens:
                    continue
                for d in match(s, g, vs, {}):
                    z = self.args(f, d)
                    if z is not None:
                        return (*z, n)

    def proposals(self, g):
        tokens = set(g)
        scores = Counter()
        hints = defaultdict(list)
        for j, k in enumerate(features(g)):
            freq = self.count[j, k]
            tot = sum(freq.values()) + 10
            for n, v in freq.items():
                scores[n] += v * (j + 1) / tot
        for old, n, m in self.templates[shape(g)][:100]:
            trans = dict(zip(old, g))
            if tuple((trans[x] for x in old)) != g:
                continue
            hints[n].append({v: tuple((trans.get(x, x) for x in z)) for v, z in m})
            scores[n] += 1
        for n in list(dict(scores.most_common(100))) if self.learn else list(self.rules)[:100]:
            _, f, e, s, vs, need = self.rules[n]
            if not need <= tokens or len(s) > len(g):
                continue
            for base in match(s, g, vs, {}):
                missing = vs - base.keys()
                if len(missing) > 1:
                    continue
                opts = list(hints[n]) if missing else [{}]
                if missing:
                    v = next(iter(missing))
                    for h in e:
                        if v not in h:
                            continue
                        p = sub(h, base)
                        if len(p) < 3 or p[1] == v:
                            continue
                        for fact in self.facts.get(p[1], ()):
                            if len(p) > len(fact) or len(fact) > len(p) + 32:
                                continue
                            for d in match(h, fact, vs, base):
                                opts.append({v: d[v]})
                            if len(opts) > getattr(self, 'factcap', 14):
                                break
                    opts.extend(({v: x} for x in base.values()))
                seen = set()
                for extra in opts:
                    d = {**extra, **base}
                    pf = self.args(f, d)
                    if pf is None:
                        continue
                    hyps = tuple((sub(h, d) for h in e))
                    if g in hyps or hyps in seen or any((len(h) > 70 for h in hyps)):
                        continue
                    seen.add(hyps)
                    yield (n, pf, hyps, bool(missing))

class Dual(Search):

    def grow(self, names):
        for n in names:
            dv, f, e, s = A[n]
            if dv:
                continue
            a = spec(n)
            if s[0] != '|-':
                self.syn[s[0]].append(a)
            elif e:
                self.rules[n] = a
            else:
                self.direct[s[1]].append(a)
                self.facts[s[1]].append(tuple(s))
        self.directproof.cache_clear()
        self.parse.cache_clear()

    def extra(self, g):
        tokens = set(g)
        for n, f, e, s, vs, need in self.rules.values():
            if len(s) > len(g) or not need <= tokens or len(vs - set(s)) > 1:
                continue
            for d in match(s, g, vs, {}):
                missing = vs - d.keys()
                if not missing:
                    opts = [d]
                else:
                    v = next(iter(missing))
                    opts = [{**d, v: x} for x in dict.fromkeys([*d.values(), *((x,) for x in g if x in variables)])]
                for b in opts:
                    pf = self.args(f, b)
                    if pf is None:
                        continue
                    hs = tuple((sub(h, b) for h in e))
                    if g not in hs and max(map(len, hs)) <= max(40, len(g) + 12):
                        yield (n, pf, hs, bool(missing))

class Agent(Dual):
    w = None

    def priority(self, h, g, c):
        base = len(h) + 8 * c + 3 * len(set(h) - set(g))
        if self.w is None:
            return base
        return base - 12 * np.tanh(np.dot(self.w, phi(h, g, c)))
ops = {'->', '<->', '/\\', '\\/'}

@lru_cache(50000)
def parts(g):
    if g[:1] == ('-.',):
        return ('-.', (g[1:],))
    if g[:1] == ('(',) and g[-1:] == (')',):
        k = 0
        for i, t in enumerate(g[1:-1], 1):
            k += (t == '(') - (t == ')')
            if k == 0 and t in ops:
                return (t, (g[1:i], g[i + 1:-1]))
    return ('', ())

def unify(p, g, d):
    if len(p) == 1 and p[0] in variables:
        return d.setdefault(p[0], g) == g
    a, x = parts(p)
    b, y = parts(g)
    return a and a == b and all((unify(l, r, d) for l, r in zip(x, y)))

class Skill(Agent):

    def __init__(self, cut):
        super().__init__(cut)
        self.lib = defaultdict(list)
        for i, t in enumerate(read('skills')):
            g = tuple(t['statement'].split()[1:])
            self.lib[parts(g)[0]].append((i, g, t['proof']))

    def lookup(self, g):
        for i, p, pf in self.lib.get(parts(g[1:])[0], []):
            d = {}
            if len(p) > len(g) - 1 or not unify(p, g[1:], d):
                continue
            args = {db.fs.lookup_f(k): self.parse('wff', v) for k, v in d.items()}
            if not all(args.values()):
                continue
            seq = sum((args.get(l, (l,)) for l in pf), ())
            db.verify([], [], list(g), list(seq))
            return (i, seq)

    @lru_cache(60000)
    def directproof(self, g):
        base = super().directproof(g)
        if base:
            return base
        u = self.lookup(g)
        if u:
            return u[1]

class Engine:

    def dual(self, g, budget=12, width=60):
        self.calls = []
        self.steps = {}
        self.links = {}
        self.costs = {}
        self.order = []
        known = {}
        todo = [(0, 0, g)]
        seen = set()
        edges = []
        stats = Counter()
        queued = {g}

        def fact(h):
            if h not in known:
                pf = self.directproof(h)
                if pf:
                    known[h] = pf
            return h in known
        while todo and len(seen) < budget and (not fact(g)):
            _, _, q = heappop(todo)
            if fact(q):
                continue
            seen.add(q)
            self.order.append(q)
            actions = []
            dups = set()
            for source, stream, cap in [('macro', self.stream('methods', q), 12), ('old', self.stream('proposals', q), getattr(self, 'oldcap', 35)), ('extra', self.stream('extra', q), width)]:
                for n, pf, hs, m in itertools.islice(stream, cap):
                    if hs in dups:
                        continue
                    dups.add(hs)
                    if q == g:
                        stats[source] += 1
                    cost = sum((not fact(h) for h in hs))
                    if source == 'macro':
                        self.calls.append((n, q, hs))
                    actions.append((cost, hs))
                    edges.append((q, n, pf, hs))
                    if not cost:
                        break
                if actions and (not actions[-1][0]):
                    break
            if actions and actions[-1][0]:
                changed = False
            changed = bool(actions and (not actions[-1][0]))
            while changed:
                changed = False
                for y, n, pf, hs in reversed(edges):
                    if y not in known and all((h in known for h in hs)):
                        if isinstance(n, int):
                            seq = sum((known[hs[x]] if isinstance(x, int) else (x,) for x in pf), ())
                        else:
                            seq = pf + sum((known[h] for h in hs), ()) + (n,)
                        if len(seq) > 5000:
                            continue
                        self.steps[y] = n
                        self.links[y] = hs
                        known[y] = seq
                        changed = True
                        stats['fired'] += 1
            pending = []
            for c, hs in actions:
                for h in hs:
                    if h not in queued and h not in known:
                        self.costs[h] = c
                        queued.add(h)
                        pending.append((h, c, len(queued)))
            if pending:
                for val, (h, c, index) in zip(self.rankbatch(pending, g), pending):
                    heappush(todo, (val, index, h))
        self.graph = edges
        self.experience = (seen, known, queued)
        proof = known.get(g)
        if proof:
            db.verify([], [], list(g), list(proof))

        def path(q):
            if q not in self.steps:
                return []
            n = self.steps[q]
            return ([n] if isinstance(n, int) else []) + sum((path(h) for h in self.links[q]), [])
        return dict(methods=path(g), tries=len(self.calls), statement=' '.join(g), proof=proof, expanded=len(seen), edges=len(edges), **stats)

class K(Engine, Skill):

    def __init__(self, cut, feedback):
        super().__init__(cut)
        self.feedback = feedback
        self.bank = defaultdict(list)
        for i, (g, hs, pf, src) in enumerate(read('methods')):
            p = tuple(g[1:])
            self.bank[parts(p)[0]].append((i, p, hs, pf))

    def methods(self, q):
        candidates = []
        for i, p, hs, pf in self.bank.get(parts(q[1:])[0], ()):
            d = {}
            if len(p) >= len(q) or not unify(p, q[1:], d):
                continue
            goals = tuple((sub(h, d) for h in hs))
            if q in goals or max(map(len, goals)) > max(40, len(q) + 12):
                continue
            args = {db.fs.lookup_f(k): self.parse('wff', v) for k, v in d.items()}
            if not all(args.values()):
                continue
            a, b = self.feedback.get(str(i), (0, 0))
            if b >= 3 and (not a):
                continue
            seq = sum((args.get(x, (x,)) for x in pf), ())
            candidates.append((max(map(len, goals)) + 2 * len(hs) + 5 * (b - a) / (1 + a + b), i, seq, goals))
        for _, i, seq, goals in sorted(candidates):
            yield (i, seq, goals, False)

class L(K):

    def __init__(self, cut, library):
        super().__init__(cut, read('feedback'))
        self.extra_lib = defaultdict(list)
        self.matches = {}
        for t in library:
            p = tuple(t['statement'].split()[1:])
            self.extra_lib[parts(p)[0]].append((p, t))

    @lru_cache(60000)
    def directproof(self, g):
        base = super().directproof(g)
        if base:
            return base
        for p, t in self.extra_lib.get(parts(g[1:])[0], ()):
            d = {}
            if len(p) >= len(g) or not unify(p, g[1:], d):
                continue
            args = {db.fs.lookup_f(k): self.parse('wff', v) for k, v in d.items()}
            if not all(args.values()):
                continue
            seq = sum((args.get(l, (l,)) for l in t['proof']), ())
            db.verify([], [], list(g), list(seq))
            self.matches[g] = t['id']
            return seq

class Shared:
    dual = Engine.dual

    def stream(self, name, q):
        key = (name, q)
        if key not in self.cache:
            self.cache[key] = ([], iter(getattr(self, name)(q)))
        values, it = self.cache[key]
        yield from values
        for item in it:
            values.append(item)
            yield item

class N(Shared, L):
    pass

@lru_cache(100000)
def relation(s):
    if s[:2] != ('|-', '(') or s[-1] != ')':
        return
    for i, c in enumerate(s[2:-1], 2):
        if i == 2:
            depth = 0
        if not depth and c in ('->', '<->'):
            return (c, s[2:i], s[i + 1:-1])
        depth += (c == '(') - (c == ')')

class Bridge(N):

    def index(self):
        self.ix = defaultdict(list)
        self.paths = defaultdict(list)
        for n, f, e, s, vs, need in self.direct.get('(', ()):
            r = relation(s)
            if not r:
                continue
            op, *sides = r
            for j, left in enumerate(sides):
                right = sides[1 - j]
                if len(left) < 2 or not vs.issubset(left) or left == right:
                    continue
                self.ix[op, j, left[0]].append((left, right, vs, set(left) - vs, f, n))
        for n, f, e, s, vs, need in self.rules.values():
            r = relation(s)
            missing = vs - set(s)
            if not r or len(s) != 6 or (not 1 <= len(missing) <= 2) or (len(e) > 3):
                continue
            if not all((t == 'wff' for t, v in f)):
                continue
            op, x, y = r
            if len(x) != 1 or len(y) != 1 or x == y or (not {x[0], y[0]} <= vs):
                continue
            links = {}
            for h in e:
                p = relation(tuple(h))
                if p:
                    for j in range(2):
                        if len(p[1 + j]) == len(p[2 - j]) == 1 and p[1 + j][0] in {x[0], y[0]} and (p[2 - j][0] in missing):
                            links[p[2 - j][0]] = (p[0], j, p[1 + j][0])
            if links.keys() == missing:
                self.paths[op].append((n, f, e, x[0], y[0], links))
        self.neighbors.cache_clear()

    @lru_cache(2048)
    def neighbors(self, op, j, x):
        results = {}
        for left, right, vs, need, f, n in self.ix.get((op, j, x[0]), ()):
            if len(left) > len(x) or not need.issubset(x):
                continue
            for d in match(left, x, vs, {}):
                y = sub(right, d)
                if y != x and len(y) <= 40 and self.args(f, d):
                    results[y] = min(results.get(y, 99), 0 if n.startswith('df-') else 1)
        return sorted(results, key=lambda y: (results[y], len(y)))[:5]

    def bridges(self, q):
        r = relation(q)
        if not r:
            return
        op, a, b = r
        seen = set()
        count = 0
        for n, f, e, x, y, links in self.paths[op]:
            base = {x: a, y: b}
            opts = [self.neighbors(t, j, base[u]) for t, j, u in links.values()]
            for vals in itertools.product(*opts):
                d = {**base, **dict(zip(links, vals))}
                hs = tuple((sub(h, d) for h in e))
                if q in hs or hs in seen or max(map(len, hs)) > 60:
                    continue
                seen.add(hs)
                pf = self.args(f, d)
                if pf is None:
                    continue
                yield (n, pf, hs, True)
                count += 1
                if count >= 30:
                    return

class Safe(Bridge):

    def methods(self, q):
        yield from K.methods(self, q)

    def extra(self, q):
        stream = super().extra(q)
        first = list(itertools.islice(stream, 60))
        yield from first

        def closes(action):
            return all((self.directproof(h) for h in action[2]))
        if self.variant in ('w', 'both', 'equal'):
            for item in itertools.islice(stream, 150 if self.variant == 'equal' else 120):
                if closes(item):
                    yield item
                    return
        if self.variant in ('b', 'both'):
            for item in self.bridges(q):
                if closes(item):
                    yield item
                    return
