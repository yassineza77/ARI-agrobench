# AgroBench 1.3.0-ajse-draft — frozen training integration

This is a separate revision candidate, not a published release or a completed benchmark. Install next to `scripts_ajse_v2`, never over it. The optimization stage is finished; final training and held-out evaluation have not been run. No hyperparameter search is performed by this version.

## Frozen protocol

- Dataset: existing `data_70_15_15_corrected`, 807/172/173 images and 1151/243/239 boxes. Local `data.yaml` must retain the correct absolute root. Published `SHA256SUMS.txt` and `DATASET_HASH.txt` must remain installed. The new code additionally pins the actual archived manifest SHA-256 and the three partition fingerprints.
- Four winners, exact effective optimizer groups, initial weights, environment and source report fingerprint are in `frozen_training_config.json`. The configuration file itself is SHA-256 pinned in `benchmark_protocol.py`. Seeds used for tuning: 1004, 2026, 3407. Final training: 4517, 6029, 7919. Pilot: seed 4517, one epoch in its own directory, never used as a final checkpoint. Corruption seed remains 1004.
- D4 and optimization routines are taken from the uploaded `train_optimization_study.py`, with the original controlled training base classes and Faster R-CNN dataset adapter. All four models use 100 epochs, 416 pixels, physical batch 8, exact balanced D4 and common validation AP50 selection (then AP50–95, then earliest epoch). No test-score-based decisions. Native model initialization is checked against the actual optimization pretrained weight hashes. RT-DETR is seeded, not bitwise deterministic.
- The corruption generation, common evaluator, metrics, paired bootstrap and plotting/analysis functions are preserved byte-for-byte. The grid is exactly 625 conditions (624 corruptions + clean). Evaluation uses FP32, confidence 0.001, NMS IoU 0.6 where applicable, detector cap 300, COCO AP maxDets 100, and batch 8 for full robustness evaluation.
- Final training records include effective optimizer groups, learning-rate history, successful optimizer steps, exact augmentation count audit, selected checkpoint hash and validation history. All 12 final checkpoints are verified before any full test evaluation. Pilot is validation only. Test bytes are read for integrity checking before training, not scored. Completed training runs can be reused only after verification; incomplete runs are never overwritten. Full robustness evaluation is not automatically resumed; use exact completed run directories when analyzing.

## Installation and preflight

Place `AgroBench_v1_3_0_AJSE.zip` in the project root. Before extracting, check that `scripts_ajse_v3` does not exist.

```bash
cd ~/Desktop/Agrobench_and_ARI
source ~/AI/bin/activate
test ! -e scripts_ajse_v3 && unzip AgroBench_v1_3_0_AJSE.zip
cd scripts_ajse_v3
sha256sum -c SOURCE_SHA256SUMS.txt
python preflight.py
python -m unittest discover -v
```

Use the original AI environment; do not upgrade packages. The official pretrained files are loaded directly from `../scripts_ajse_v2/{yolov8n.pt,yolo11n.pt,rtdetr-l.pt}` and the original Torch hub cache for Faster R-CNN. If Ultralytics' AMP check needs a relative `yolo11n.pt`, create a symlink only if absent: `ln -s ../scripts_ajse_v2/yolo11n.pt yolo11n.pt`. Do not replace original pretrained files. If preflight fails, inspect the error; do not regenerate or weaken fingerprints. Check disk space (`df -h .`) before training. Epoch checkpoint retention is substantial, particularly for RT-DETR; each run checks a minimum available-space threshold, but this is not a guarantee of total capacity. No historical artifacts are deleted.

## Stage 1: validation-only smoke gate

```bash
python run_experiment_stage.py pilot-train --execute
python run_experiment_stage.py pilot-eval --execute
SMOKE=$(find ../Benchmark_Results_v3 -maxdepth 1 -type d -name 'AgroBench_Run_SMOKE_seed4517_*' | sort | tail -n 1)
test -n "$SMOKE" && SMOKE=$(realpath "$SMOKE")
python validate_protocol.py --smoke "$SMOKE"
```

All 4 pilot records must be complete, and the smoke run must contain exactly 40 rows with prediction hashes, frozen validation GT and AP50 parity. The one-epoch pilot is only an execution check; AP is not a model-selection result. Inspect local logs. The next stage is prohibited without a valid smoke gate.

## Stage 2: final training (12 runs)

```bash
python run_experiment_stage.py train --smoke-run "$SMOKE"
python run_experiment_stage.py train --smoke-run "$SMOKE" --execute
```

The first command is dry-run only; the second executes all 12 sequentially and stops on failure. Optionally use `--seed 4517`, `--seed 6029`, or `--seed 7919` to run one seed. A verified completed training run is skipped when re-running the launcher. If a run is incomplete, inspect and archive it explicitly before restarting; no automatic deletion or resume. Final outputs: `../Trains/runs/train_agro_v3/<model>_seed<seed>/`. Do not change configurations based on these final validation scores.

## Stage 3: final robustness evaluation (after all twelve training runs pass)

```bash
python run_experiment_stage.py evaluate --smoke-run "$SMOKE"
python run_experiment_stage.py evaluate --smoke-run "$SMOKE" --execute
```

The final result root is `../Benchmark_Results_v3`. Each of three full runs contains 2500 rows and per-image prediction records; total 7500 conditions and 1,297,500 image-level inference instances. Use exact completed output paths from the logs. Do not automatically choose a run by AP or ARI. No modifications to model training after held-out evaluation.

## Stage 4: post-evaluation analyses

Set R1/R2/R3 to the exact completed full run directories printed by the launcher (one per seed). Keep analysis directories distinct and do not overwrite earlier outputs.

```bash
python validate_protocol.py --runs "$R1" "$R2" "$R3"
python analyze_training_seeds.py --runs "$R1" "$R2" "$R3" --out ../AJSE_v3_Seed_Analysis
python benchmark_latency.py --smoke-run "$SMOKE" --out ../AJSE_v3_Latency
python paired_bootstrap.py --runs "$R1" "$R2" "$R3" --resamples 20 --out ../AJSE_v3_Bootstrap_Pilot
python paired_bootstrap.py --runs "$R1" "$R2" "$R3" --resamples 1000 --out ../AJSE_v3_Bootstrap_Final
python plot_final_results.py --runs "$R1" "$R2" "$R3" --latency ../AJSE_v3_Latency --out ../AJSE_v3_Figures
python generate_selection_guidelines.py --runs "$R1" "$R2" "$R3" --latency ../AJSE_v3_Latency --out ../AJSE_v3_Guidelines
```

Run the bootstrap pilot before the final bootstrap. These intervals are conditional on fixed trained checkpoints and paired images, not estimates of new training variability. SD across seeds is separately reported. The examples and failure cases scripts retain their original command-line interfaces (`--help`). Latency is desktop GPU file-to-detections, not embedded hardware performance.

## Verification status and limits

See `AUDIT_REPORT.md` and `SANDBOX_TEST_LOG.txt`. The supplied archive did not include image/label bytes, pretrained or selected weight files, or `DATASET_HASH.txt`; local preflight is mandatory. The sandbox is CPU-only with different PyTorch and no pycocotools. 19 tests passed; two COCO tests were blocked and one COCO parity test skipped. All 22 tests must pass locally (no skips/errors) before proceeding to the pilot. The package has not performed CUDA training or real-dataset inference. No claim of final validated GPU compatibility or final performance is made.
