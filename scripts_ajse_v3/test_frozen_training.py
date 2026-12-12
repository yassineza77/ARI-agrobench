import unittest,math,json,tempfile
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch
import torch
from torch import nn
import benchmark_protocol as p
import frozen_training as f
from provenance import selection

class FrozenTests(unittest.TestCase):
    def test_d4(self): f.self_test()
    def test_configs(self):
        c=p.frozen_config(); self.assertEqual(set(c['optimization_seeds']) & set(p.TRAIN_SEEDS),set())
        self.assertEqual(p.CORRUPTION_SEED,1004)
        for m,s in c['models'].items():
            self.assertEqual(f.config_id(f.configuration(Namespace(model=m))),s['config_id'])
            r=dict(model=m,effective_optimizer=s['effective_optimizer'],optimizer_groups=s['effective_optimizer_groups'],optimizer_initial_lrs=s['effective_initial_lrs'],effective_warmup_bias_lr=s['effective_warmup_bias_lr'])
            f.verify_effective(r,True)
            r['optimizer_initial_lrs']=[999]
            with self.assertRaises(RuntimeError): f.verify_effective(r,True)
    def test_group_split_and_steps(self):
        m=nn.Sequential(nn.Linear(2,3),nn.Linear(3,1)); o=torch.optim.AdamW(m.parameters(),lr=.001)
        f.split_native_groups(o,{id(x) for x in m[0].parameters()},.1)
        self.assertEqual([g['lr'] for g in o.param_groups],[.001,.0001])
        sch=torch.optim.lr_scheduler.LambdaLR(o,lambda e:.5**e); counter={'updates':0}; h=f.track_steps(o,counter)
        m(torch.ones(1,2)).sum().backward(); o.step(); sch.step(); o.zero_grad(); h.remove()
        self.assertEqual(counter['updates'],1); self.assertTrue(math.isclose(o.param_groups[1]['lr']/o.param_groups[0]['lr'],.1))
    def test_paths(self):
        for m in p.MODELS:
            for s in p.TRAIN_SEEDS: self.assertIn('train_agro_v3',p.checkpoint(m,s).parts)
            self.assertIn('train_agro_v3_pilot',p.checkpoint(m,p.PILOT_SEED,True).parts)
    def test_config_fingerprint(self):
        with patch.object(p,'file_hash',return_value='wrong'):
            with self.assertRaises(RuntimeError): p.frozen_config()
