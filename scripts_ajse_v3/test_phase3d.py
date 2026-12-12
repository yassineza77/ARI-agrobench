import unittest,tempfile,json
from pathlib import Path
from provenance import selection,atomic_json
from validate_protocol import load_run,verify_inventory
from benchmark_protocol import *
import pandas as pd

class Tests(unittest.TestCase):
    def test_selection(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'history.csv'; p.write_text('checkpoint,mAP50,mAP5095\nepoch0.pt,0.8,0.5\nepoch1.pt,0.8,0.6\nepoch2.pt,0.8,0.6\n')
            self.assertEqual(selection(p,3),(2,(.8,.6)))
            with self.assertRaises(ValueError): selection(p,2)
    def test_incomplete_run(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t); atomic_json(p/'experiment.json',{'status':'running'})
            with self.assertRaises(ValueError): load_run(p,True)
    def test_inventory_and_tampering(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t); first={}
            for s in scenario_grid(): first.setdefault(s['family'],s)
            scenarios=list(first.values()); rows=[]; verified={'train':'t','val':'v','test':'x'}
            selections={m:dict(model=m,training_seed=PILOT_SEED,pilot=True,training_epochs=1,partition_hashes=verified,selected_checkpoint_sha256=m,status='completed',version=VERSION,frozen_config_sha256=FROZEN_CONFIG_SHA256,config_id=frozen_config()['models'][m]['config_id'],optimization=frozen_config()['models'][m]['optimization'],regime='d4') for m in MODELS}
            meta=dict(version=VERSION,smoke=True,split='val',training_seed=PILOT_SEED,scenarios=scenarios,expected_result_rows=40,verified_partition_hashes=verified,dataset_sha256='v',training_selections=selections,checkpoints={m:{'sha256':m} for m in MODELS})
            for s in scenarios:
                for m in MODELS:
                    q=p/f'{m}_{s["corruption_id"]}.json'; q.write_text('[]')
                    rows.append(dict(model=m,training_seed=PILOT_SEED,family=s['family'],severity=s['severity'],seed=s['seed'],raw_params=canonical(s['params']),corruption_id=s['corruption_id'],dataset_hash='v' if s['family']=='clean' else s['corruption_id'],checkpoint_sha256=m,prediction_file=q.name,prediction_sha256=file_hash(q),N_images=172,mAP50=.8,mAP5095=.5))
            df=pd.DataFrame(rows); verify_inventory(p,meta,df,True)
            (p/rows[0]['prediction_file']).write_text('[1]')
            with self.assertRaises(ValueError): verify_inventory(p,meta,df,True)
if __name__=='__main__': unittest.main()
