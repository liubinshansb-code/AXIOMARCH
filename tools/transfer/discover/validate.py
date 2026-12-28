import unittest,json,csv
from multi import *
from learner import masks
def records(name):
    with (HERE/name).open() as f:return list(csv.DictReader(f))
class Check(unittest.TestCase):
    def test_sizes(self):
        self.assertEqual(len(masks(6)),56)
        self.assertEqual(len(records('scores.csv')),240)
        self.assertEqual(len(records('stress.csv')),218)
        self.assertEqual(len(records('fresh.csv')),100)
    def test_environments(self):
        info=json.loads((HERE/'multi.json').read_text())
        self.assertEqual(len(info),200)
        for single,multi in zip(info[::2],info[1::2]):
            self.assertEqual(single['order'],multi['order'])
            self.assertEqual(single['rule'],multi['rule'])
            self.assertEqual(single['outer'],multi['outer'][:1])
    def test_source_and_target(self):
        for prefix in ('multi','replication'):self.check_batch(prefix)
    def check_batch(self,prefix):
        data=records(prefix+'.csv')
        info=json.loads((HERE/(prefix+'.json')).read_text())
        self.assertEqual(len(data),len(info))
        x=np.array(list(product([0,1],repeat=7)))
        with np.load(HERE/(prefix+'.npz')) as weights:
            for r,row in zip(info,data):
                i,n,g,p,rule=[r[k] for k in ('i','n','group','order','rule')]
                self.assertEqual((i,n),(int(row['id']),int(row['environments'])))
                if g is None:
                    self.assertEqual(int(row['longest64']),0)
                    continue
                z=x[:,p];w=weights[f'{i}_{n}_w'];v=weights[f'{i}_{n}_v']
                a=infer(z,g,w,v)
                ref=np.array([rule[int(''.join(map(str,b[2:6])),2)] for b in x])
                self.assertEqual(int(len(set(ref^a))==1),int(row['exact_bit']))
                for f in r['outer']:
                    y=np.array(f)[4*x[:,0]+2*x[:,1]+ref]
                    context=np.column_stack((a,np.delete(z,g,axis=1)))
                    self.assertEqual(len(np.unique(context,axis=0)),len(np.unique(np.column_stack((context,y)),axis=0)))
                if int(row['exact_bit']):self.assertEqual(row['longest64'],'64')
    def test_permutation(self):
        x,y,_=source('majority',714)
        rng=np.random.default_rng(330)
        old=identify(x,[y])
        for _ in range(10):
            p=rng.permutation(6)
            self.assertEqual(sorted(tuple(sorted(p[list(g)])) for g in identify(x[:,p],[y])),old)
if __name__=='__main__':unittest.main()
