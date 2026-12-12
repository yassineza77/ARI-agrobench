"""Acquire only the four frozen initialization files."""
import argparse
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path
from common import CONFIG, ROOT, SOURCE, protocol, verify

ASSETS = 'https://github.com/ultralytics/assets/releases/download/v8.3.0/'
FRCNN = 'https://download.pytorch.org/models/fasterrcnn_resnet50_fpn_coco-258fb6c6.pth'


def acquire(target, digest, url, local=None, check=False):
    if target.exists() or target.is_symlink() or check:
        verify(target, digest)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        candidate = Path(temp) / target.name
        if local:
            shutil.copyfile(local / target.name, candidate)
        else:
            with urllib.request.urlopen(url, timeout=90) as response, candidate.open('xb') as out:
                shutil.copyfileobj(response, out)
        verify(candidate, digest)
        os.link(candidate, target)


def main():
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--local', type=Path)
    group.add_argument('--check', action='store_true')
    args = parser.parse_args()
    for model, name in protocol.MODELS.items():
        url = ASSETS + name if name else FRCNN
        folder = ROOT / 'scripts_ajse_v2' if name else Path(torch.hub.get_dir()) / 'checkpoints'
        target = folder / url.split('/')[-1]
        digest = CONFIG['models'][model]['initial_weights_sha256']
        acquire(target, digest, url, args.local, args.check)
        if model == 'yolo11n':
            acquire(SOURCE / name, digest, url, folder, args.check)
        print('Verified', model)


if __name__ == '__main__':
    main()
