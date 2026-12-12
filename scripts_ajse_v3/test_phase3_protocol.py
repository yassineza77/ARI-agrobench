import json, tempfile, subprocess, sys, unittest
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from benchmark_protocol import scenario_grid, scenario_id
from agrobench_metrics import summarize
from prepare_valset import apply_family

class Tests(unittest.TestCase):
    def test_grid(self):
        s=list(scenario_grid()); self.assertEqual(len(s),625); self.assertEqual(len({x['corruption_id'] for x in s}),625)
    def data(self):
        rows=[]
        for f,p,s,ap in [('clean',{},0,.8),('a',{'x':1},1004,.4),('a',{'x':2},1004,.4),('b',{'x':1},1004,.8)]:
            rows.append(dict(model='yolov8n',family=f,raw_params=json.dumps(p),seed=s,mAP50=ap,dataset_hash=str(p)))
        return pd.DataFrame(rows)
    def test_metrics(self):
        d,_,_=summarize(self.data(),strict_grid=False); r=d.iloc[0]
        self.assertAlmostEqual(r.ARI,.75); self.assertAlmostEqual(r['Avg Corrupted mAP'],1.6/3); self.assertAlmostEqual(r['Relative Drop (%)'],100/3); self.assertAlmostEqual(r.mCE,100)
    def test_invalid(self):
        d=self.data(); d.loc[0,'mAP50']=0
        with self.assertRaises(ValueError): summarize(d,False)
        with self.assertRaises(ValueError): summarize(pd.concat([self.data(),self.data()]),False)
        with self.assertRaises(ValueError): summarize(self.data(),True)
    def test_fog(self):
        im=Image.new('RGB',(416,416),(90,110,150)); a=np.array(apply_family(im,'fog',{'beta':.14,'A':200})); b=np.array(apply_family(im,'fog',{'beta':.14,'A':240})); self.assertFalse(np.array_equal(a,b))
    def test_png_and_randomness(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t); images=root/'src'/'images'; labels=root/'src'/'labels'; images.mkdir(parents=True); labels.mkdir()
            Image.new('RGB',(416,416),(90,120,150)).save(images/'x.jpg'); (labels/'x.txt').write_text('0 .5 .5 .3 .3\n')
            cmd=[sys.executable,str(Path(__file__).with_name('prepare_valset.py')),'--input-images',str(images),'--input-labels',str(labels),'--output-images',str(root/'out/images'),'--output-labels',str(root/'out/labels'),'--family','cutout','--params','{"boxes":2,"max_frac":0.2,"b_noise":12.52}','--seed','1004','--clear']
            subprocess.run(cmd,check=True,capture_output=True); p=root/'out/images/x.png'; b=p.read_bytes()
            with Image.open(p) as im: self.assertEqual(im.format,'PNG')
            subprocess.run(cmd,check=True,capture_output=True); self.assertEqual(b,p.read_bytes()); self.assertEqual((root/'out/labels/x.txt').read_text(),(labels/'x.txt').read_text())
if __name__=='__main__': unittest.main()
