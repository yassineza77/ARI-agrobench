# Verification report • v1.3.0

Run on 2026-12-12 using the existing Python 3.10.12 environment. No dependency installation, training or detector inference was performed.

| Check | Outcome |
|---|---|
| Historical source verification | PASS. Original and restored local release each match all 37 stored digests. |
| Historical unit tests | PASS. 22 tests, zero failures or skips. |
| Setup tests | PASS. 4 tests for offline acquisition, corrupt input, overwrite refusal and invalid manifest. |
| Dependency imports | PASS. Frozen package versions matched. CUDA build 12.8. PyTorch emitted a pynvml deprecation warning. |
| Strict hardware check | FAILED. No CUDA GPU visible in this session. Full historical GPU preflight skipped. |
| Dataset | PASS. Verified extracted V2 dry run, installed into isolated checkout, passed unchanged validate_dataset for all splits. |
| Initial weights | PASS. Four local model files matched historical hashes. Offline installation and check mode succeeded in isolation. |
| Selected models and histories | PASS. 12 selected checkpoints, validation histories, augmentation counts and optimizer update histories matched recorded hashes. Epoch selections reproduced from validation histories. |
| Final runs | PASS. Historical load_runs validated three runs with all 7,500 prediction files. Three master hashes and 7,500 unique within-seed detector-condition pairs verified. |
| Aggregate evidence | PASS. Overall and family tables reproduced for all seeds at 1e-12 absolute and relative tolerance. Predictions were hashed, not rescored. |
| Git | Tracked diff whitespace check passed. Pattern scan of local Git patch history found no tested credential markers. History still includes previous images. |
| Fresh installation and network | SKIPPED. No changes to the environment. Online downloads, wheel availability and full fresh GPU execution remain unverified. |

Repeat the public checks using the README, python -m unittest discover -s tests, and python -m unittest discover -s scripts_ajse_v3 in the full environment. The test results in the nested historical log predate this release audit.

## Public archive

Extracted the candidate into a separate directory. All 30 distributed historical entries matched their original checksums. Seven private omissions were reported as expected. General environment checks, aggregate verification, 22 source tests and four setup tests passed there. Python source compilation, JSON parsing, YAML parsing of citation and environment records, and CSV column-count checks passed. Citation and Zenodo metadata were not validated by external services.

The package uses an explicit file-type and directory filter over the Git candidate inventory. A text scan checked common absolute workstation paths, GitHub token prefixes, AWS key IDs, private-key headers and common credential assignments. No matches were found in the public candidate. Pattern scanning does not prove absence of every possible secret.
