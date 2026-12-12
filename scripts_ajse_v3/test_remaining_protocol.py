import unittest
import numpy as np
from paired_bootstrap import prepare,sample_ap,ap_from_flags
from analyze_training_seeds import exact_tau

class Tests(unittest.TestCase):
    def test_tau(self):
        t,p=exact_tau([1,2,3,4],[4,3,2,1]); self.assertAlmostEqual(t,-1); self.assertAlmostEqual(p,2/24)
    def test_perfect(self):
        rec=[dict(image_id=str(i),prediction=dict(boxes=[[0,0,10,10]],scores=[.8],labels=[0]),target=dict(boxes=[[0,0,10,10]],labels=[0])) for i in range(2)]
        pre=prepare(rec,['0','1']); self.assertAlmostEqual(sample_ap(pre,np.array([2,0])),1); self.assertAlmostEqual(sample_ap(pre,np.array([1,1])),1)
    def test_empty(self):
        self.assertEqual(ap_from_flags(np.array([],bool),2),0)
    def test_false_positive(self):
        self.assertAlmostEqual(ap_from_flags(np.array([False,True]),1),.5)
    def test_replica_ties(self):
        rec=[dict(image_id='a',prediction=dict(boxes=[[20,20,30,30],[0,0,10,10]],scores=[.8,.8],labels=[0,0]),target=dict(boxes=[[0,0,10,10]],labels=[0]))]
        self.assertAlmostEqual(sample_ap(prepare(rec,['a']),np.array([2])),.5)
    def test_duplicate_prediction(self):
        rec=[dict(image_id='a',prediction=dict(boxes=[[0,0,10,10],[0,0,10,10]],scores=[.9,.8],labels=[0,0]),target=dict(boxes=[[0,0,10,10]],labels=[0]))]
        prep=prepare(rec,['a']); self.assertEqual(prep[2].tolist(),[True,False]); self.assertAlmostEqual(sample_ap(prep,np.array([2])),1)
    def test_coco_parity_if_available(self):
        import importlib.util
        if importlib.util.find_spec('pycocotools') is None: self.skipTest('pycocotools unavailable')
        import torch
        from unified_evaluator import make_metric
        rec=[dict(image_id='a',prediction=dict(boxes=[[20,20,30,30],[0,0,10,10]],scores=[.8,.8],labels=[0,0]),target=dict(boxes=[[0,0,10,10]],labels=[0])),dict(image_id='b',prediction=dict(boxes=[],scores=[],labels=[]),target=dict(boxes=[[2,2,8,8]],labels=[0]))]
        def tensor(d): return {k:torch.tensor(v,dtype=torch.long if k=='labels' else torch.float32).reshape(-1,4) if k=='boxes' else torch.tensor(v,dtype=torch.long if k=='labels' else torch.float32) for k,v in d.items()}
        pre=prepare(rec,['a','b'])
        for counts in [np.array([1,1]),np.array([2,0]),np.array([1,2])]:
            expanded=[r for r,c in zip(rec,counts) for _ in range(c)]
            metric=make_metric(); metric.update([tensor(r['prediction']) for r in expanded],[tensor(r['target']) for r in expanded]); self.assertAlmostEqual(sample_ap(pre,counts),float(metric.compute()['map_50']),places=6)
if __name__=='__main__': unittest.main()
