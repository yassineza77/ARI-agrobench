"""Report installation differences without changing the Python environment."""
import argparse
import importlib
import shutil
from common import CONFIG, SOURCE, verify
from provenance import environment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--strict', action='store_true')
    args = parser.parse_args()
    missing = []
    for line in (SOURCE / 'SOURCE_SHA256SUMS.txt').read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        path = SOURCE / name
        if not path.is_file():
            if path.parent != SOURCE / 'evidence':
                raise FileNotFoundError(name)
            missing.append(path.name)
        else:
            verify(path, digest)
    print('Unavailable historical evidence:', missing)
    if args.strict and missing:
        raise SystemExit('Incomplete historical evidence')
    for package in ('numpy', 'pandas', 'PIL', 'yaml', 'scipy', 'cv2', 'matplotlib',
                    'torch', 'torchvision', 'torchmetrics', 'pycocotools.coco',
                    'albumentations', 'skimage', 'ultralytics'):
        importlib.import_module(package)
    import torch
    actual = environment()
    differences = {k: actual.get(k) for k,v in CONFIG['environment'].items() if actual.get(k) != v}
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'unavailable'
    print('Environment deviations:', differences, 'GPU:', gpu, 'CUDA:', torch.version.cuda)
    if args.strict and (differences or 'RTX 5080' not in gpu or torch.version.cuda != '12.8' or not shutil.which('sha256sum')):
        raise SystemExit('Historical environment unavailable')


if __name__ == '__main__':
    main()
