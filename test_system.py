import unittest,tempfile,json,shutil
from pathlib import Path
from system import checked
from samples import ROOT,DATA,prepare,groups,digest,dump
from ranker import train,score
import numpy as np
cfg=json.loads((ROOT/'config.json').read_text())

class TestSystem(unittest.TestCase):
    def test_split(self):
        x,a,b,stats,rows=prepare(cfg)
        self.assertEqual((len(x),len(a),len(b)),(1250,468,114))
        self.assertEqual(stats['opposite_rows'],383)
        self.assertEqual(stats['tied_groups'],23)
        self.assertEqual(stats['zero'],19)
        self.assertEqual(len(rows),len(set(t['group'] for t in rows)))
        self.assertFalse(set(map(tuple,a)) & set(map(tuple,np.vstack([b,-b]))))
        for p,q in zip((a,b),groups(x[::-1],707,20)[:2]):np.testing.assert_array_equal(p,q)
    def test_single_direction_and_draw(self):
        v=np.eye(19,dtype=int)
        a,b,stats,_=groups(np.array([v[0],-v[1],v[2],-v[2],v[3],v[3],-v[3]]),707,0)
        self.assertEqual(set(map(tuple,a)),set(map(tuple,[v[0],-v[1],v[3]])))
    def test_reproducibility(self):
        _,x,y,_,_=prepare(cfg)
        a,_=train(cfg,714,x,y);b,_=train(cfg,714,x,-y)
        for name in a:np.testing.assert_array_equal(a[name],b[name])
        np.testing.assert_allclose(a['scale'],x.std(0)+1)
        np.testing.assert_allclose(a['lateral'],a['lateral'].transpose(0,2,1))
        self.assertTrue(np.all(np.diagonal(a['lateral'],axis1=1,axis2=2)==0))
        for k in ['local','frozen','mlp']:
            np.testing.assert_allclose(score(a,y,k),-score(a,-y,k),atol=1e-12)
    def test_tamper(self):
        with tempfile.TemporaryDirectory() as folder:
            f=Path(folder)
            dump(f/'config.json',cfg)
            dump(f/'manifest.json',{'files':{'config.json':digest(f/'config.json')},'inputs':{}})
            self.assertEqual(checked(f),cfg)
            dump(f/'config.json',{})
            with self.assertRaises(ValueError):checked(f)
    def test_invalid_shapes(self):
        x,t,v,*_=prepare(cfg)
        with self.assertRaises(ValueError):train(dict(cfg,width=191),714,t,v)

if __name__=='__main__':unittest.main()
