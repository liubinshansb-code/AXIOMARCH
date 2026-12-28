import json
import unittest
from mathai import ROOT,discover

class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.data=json.loads((ROOT/'examples/relations.json').read_text())
    def test_group(self):
        result=discover(self.data)
        self.assertEqual(result['status'],'consistent')
        self.assertEqual(result['columns'],(0,3))
        self.assertEqual(len(result['encoding']),32)
    def test_reorder(self):
        self.data['inputs']=[row[::-1] for row in self.data['inputs']]
        self.assertEqual(discover(self.data)['columns'],(1,4))
    def test_no_evidence(self):
        self.data['outputs']=[[0]*32]
        self.assertEqual(discover(self.data)['status'],'undetermined')
    def test_invalid(self):
        for invalid in [None,{'inputs':[],'outputs':[]},dict(self.data,outputs=[[0,1]])]:
            with self.assertRaises(ValueError):discover(invalid)
        self.data['inputs'][0]=self.data['inputs'][1]
        with self.assertRaises(ValueError):discover(self.data)
