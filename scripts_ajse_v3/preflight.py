#!/usr/bin/env python3
"""Read-only local verification. No training or test-set inference."""
import json,shutil,torch
from benchmark_protocol import *
from provenance import environment,hashes,TRAIN_FILES,EVAL_FILES
from validate_protocol import validate_dataset
from frozen_training import config_id

def main():
    c=frozen_config()
    if environment()!=c['environment']: raise RuntimeError(f'Software mismatch: {environment()}')
    if not torch.cuda.is_available() or 'RTX 5080' not in torch.cuda.get_device_name(0): raise RuntimeError('Expected RTX 5080 CUDA workstation')
    if torch.version.cuda!='12.8': raise RuntimeError('Expected CUDA runtime 12.8')
    print('Environment matches:',json.dumps(environment(),indent=2))
    print('Dataset:',validate_dataset())
    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights
    url=FasterRCNN_ResNet50_FPN_Weights.DEFAULT.url
    for m,n in MODELS.items():
        spec=c['models'][m]
        w=ROOT/'scripts_ajse_v2'/n if n else Path(torch.hub.get_dir())/'checkpoints'/url.rsplit('/',1)[-1]
        if config_id(spec['optimization'])!=spec['config_id'] or file_hash(w)!=spec['initial_weights_sha256']: raise RuntimeError(f'Configuration/weights mismatch: {m}')
        print('PASS pretrained/configuration:',m,w)
    if file_hash(Path(__file__).parent/'evidence/winning_configurations.json')!=c['selection_report_sha256']: raise RuntimeError('Selection report changed')
    print('Frozen training config:',FROZEN_CONFIG_SHA256)
    print('Source hashes:',json.dumps(hashes(sorted(set(TRAIN_FILES+EVAL_FILES))),indent=2))
    print(f'Free disk: {shutil.disk_usage(ROOT).free/2**30:.2f} GiB')
    print('PASS preflight; no test-set predictions generated.')
if __name__=='__main__': main()
