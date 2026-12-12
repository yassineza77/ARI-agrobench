# ARI-AgroBench v1.3.0

This release supports *Rethinking Agricultural Object Detector Selection under Field-Relevant Image Corruptions*. It compares YOLOv8n, YOLO11n, RT-DETR-L and Faster R-CNN on Potato Late Blight Dataset Version 2.

**Start with the aggregate evidence.** The three final runs contain 7,500 detector-condition measurements across 173 test images, representing 1,297,500 image-level inference instances. The following means give each of the three training seeds equal weight.

| Detector | Clean AP50 | Mean corrupted AP50 | ARI |
|---|---:|---:|---:|
| Faster R-CNN | 0.7986 | 0.6342 | 0.8022 |
| RT-DETR-L | 0.7919 | 0.5073 | 0.6736 |
| YOLOv8n | 0.7592 | 0.4606 | 0.6331 |
| YOLO11n | 0.7491 | 0.4007 | 0.5585 |

ARI gives each corruption family equal weight. Corrupted AP50 gives each scenario equal weight. See [metric definitions](docs/METRICS.md) before interpreting ratios.

## Verify the tables

From the repository root in a fresh Python 3.10 environment on Linux, run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.2.6 pandas==2.2.3
python setup/verify_results.py
```

The verifier checks the master CSV hashes against public metadata, scenario inventories, training history hashes and selected epochs. It recomputes per-seed overall and family summaries without images, model files, a GPU or raw predictions. It cannot remeasure AP from detector outputs.

## Explore the release

- [Publication inventory](publication/README.md) describes the original tables and redacted records.
- [Protocol](docs/PROTOCOL.md) explains the training and evaluation design.
- [Dataset preparation](docs/DATASET.md) verifies and installs a separately obtained V2 archive.
- [Reproduction guide](docs/REPRODUCTION.md) covers strict execution and general installation.
- [Portability](PORTABILITY_REPORT.md) and [verification](RELEASE_TEST_REPORT.md) describe known limitations.

The preserved implementation in `scripts_ajse_v3/` identifies itself as `1.3.0-ajse-draft`. Its nested README, audit and sandbox log record an earlier development state. Optimization, final training and test evaluation are complete. No final paired bootstrap, standalone latency study, selection guidelines or failure-case analysis is claimed here.

Seven historical evidence files with local paths are withheld. Public derivatives cannot satisfy their historical checksums. Strict historical preflight requires access to the original winning report. See the [reproduction guide](docs/REPRODUCTION.md).

## Citation and licensing

Cite this software by version using [CITATION.cff](CITATION.cff) and the [methodological article](https://doi.org/10.1016/j.mex.2026.104068). The [previous software release](https://doi.org/10.5281/zenodo.21845221) has a separate DOI. The project software is distributed under the [MIT license](LICENSE). Third-party software, data and weights retain their own terms. Review the applicable terms before redistributing a combined system.
