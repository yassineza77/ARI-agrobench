import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'setup'))
from download_pretrained_weights import acquire
from setup_dataset import inspect
from common import verify


class SetupTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.target = self.root / 'out' / 'model.pt'
        (self.root / 'model.pt').write_bytes(b'model')
        self.digest = hashlib.sha256(b'model').hexdigest()

    def test_offline(self):
        acquire(self.target, self.digest, '', self.root)
        acquire(self.target, self.digest, '', check=True)

    def test_corrupt(self):
        with self.assertRaises(ValueError):
            acquire(self.target, '0'*64, '', self.root)
        self.assertFalse(self.target.exists())

    def test_no_replacement(self):
        self.target.parent.mkdir()
        self.target.write_bytes(b'old')
        with self.assertRaises(ValueError):
            acquire(self.target, self.digest, '', self.root)
        self.assertEqual(self.target.read_bytes(), b'old')

    def test_reject_manifest(self):
        (self.root / 'SHA256SUMS.txt').write_text('invalid')
        with self.assertRaises(ValueError):
            inspect(self.root)
