"""Run on the user's AI environment before any training. Requires torchmetrics/pycocotools."""
import tempfile,unittest
from pathlib import Path
import torch
from PIL import Image
from unified_evaluator import make_metric,ground_truth,normalize_prediction,matched

class TestCommon(unittest.TestCase):
    def test_perfect_prediction(self):
        with tempfile.TemporaryDirectory() as t:
            d=Path(t); p=d/'x.png'; Image.new('RGB',(416,416)).save(p); (d/'x.txt').write_text('0 .5 .5 .5 .5\n')
            gt=ground_truth(p,d); pred=normalize_prediction(gt['boxes'],torch.tensor([.95]),gt['labels'])
            metric=make_metric(); metric.update([pred],[gt]); r=metric.compute()
            self.assertAlmostEqual(float(r['map_50']),1.,places=5); self.assertAlmostEqual(float(r['map']),1.,places=5)
            self.assertEqual(matched(pred,gt)[:3],(1,0,0))
    def test_empty_prediction(self):
        gt={'boxes':torch.tensor([[10.,10.,30.,30.]]),'labels':torch.tensor([0])}
        pred=normalize_prediction(torch.empty((0,4)),torch.empty(0),torch.empty(0,dtype=torch.long))
        m=make_metric(); m.update([pred],[gt]); self.assertAlmostEqual(float(m.compute()['map_50']),0.,places=5)
        self.assertEqual(matched(pred,gt)[:3],(0,0,1))
if __name__=='__main__': unittest.main()
