"""Verify a pristine V2 extraction and install an independent working copy."""
import argparse
import json
import shutil
import tempfile
from pathlib import Path
from common import CONFIG, ROOT, protocol, verify


def inspect(source):
    sums = source / 'SHA256SUMS.txt'
    verify(sums, CONFIG['dataset_manifest_sha256'])
    if (source / 'DATASET_HASH.txt').read_text().split() != [CONFIG['dataset_manifest_sha256'], 'SHA256SUMS.txt']:
        raise ValueError('Unexpected dataset identity')
    entries = [line.split(maxsplit=1) for line in sums.read_text().splitlines()]
    expected = {name for _, name in entries}
    actual = {str(p.relative_to(source)) for p in source.rglob('*') if p.is_file()}
    if actual != expected | {'SHA256SUMS.txt', 'DATASET_HASH.txt'}:
        raise ValueError('Unexpected dataset inventory')
    for digest, name in entries:
        verify(source / name, digest)
    for split, count in [('train', 807), ('val', 172), ('test', 173)]:
        images = source / split / 'images'
        if len(protocol.image_paths(images)) != count or protocol.dataset_hash(images, source / split / 'labels') != CONFIG['partition_hashes'][split]:
            raise ValueError(f'Unexpected {split} partition')
    return actual


def install(source, dry_run=False):
    files = inspect(source)
    destination = protocol.DATASET
    if dry_run:
        print('Verified V2 archive and all three partitions')
        return
    if destination.exists() or destination.is_symlink():
        raise FileExistsError('Refusing to replace an existing dataset')
    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        stage = Path(temp) / 'dataset'
        stage.mkdir()
        for name in files - {'data.yaml'}:
            target = stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / name, target)
        yaml = 'path: ' + json.dumps(str(destination)) + '\n' + (source / 'data.yaml').read_text()
        (stage / 'data.yaml').write_text(yaml)
        stage.rename(destination)
    print('Installed independent working copy')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    install(args.source.resolve(), args.dry_run)
