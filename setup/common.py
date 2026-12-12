"""Shared access to the unmodified protocol."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'scripts_ajse_v3'
sys.path.insert(0, str(SOURCE))
import benchmark_protocol as protocol

CONFIG = protocol.frozen_config()


def verify(path, expected):
    if protocol.file_hash(path) != expected:
        raise ValueError(f'Fingerprint mismatch for {path.name}')
