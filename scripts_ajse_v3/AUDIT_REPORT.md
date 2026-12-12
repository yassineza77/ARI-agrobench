# Pre-integration audit

Input: `AgroBench_PreIntegration_Audit.tar.gz` (uploaded archive).

## Independently verified in the archive

- 54 completed optimization metadata records, with identical software environments and partition fingerprints. Every recorded source hash matched the corresponding archived source. All 162 validation, augmentation and optimizer-history file hashes matched (three histories per run).
- Recomputed checkpoint selection for all 54 runs using AP50, AP50–95, earliest epoch. Checked 5,400 rows in each history category and optimizer update count consistency. Matched historical CSV scores to metadata.
- Reconstructed the three dataset partition fingerprints from the archived per-file checksum manifest. Recomputed exact D4 assignments and confirmed per-epoch counts for every run, 5,400 epoch rows. This checks the archived records, not the actual image/label bytes or actual pixels presented to training.
- Four redundant baseline/warmup model-seed pairs were confirmed using byte-identical validation, augmentation and update histories, and matching effective optimizer metadata. There were 28 nominal search runs, 26 distinct nominal candidates after deduplication, and 24 corrected shortlist confirmation records. The corrected inventory of 52 includes the original 28 nominal search records; 50 records remain if those two redundant search records are excluded as well. Total historical run records: 54, including two additional redundant YOLO11n confirmation runs.
- All winning configuration IDs, initial-weight hashes and effective parameter groups/LRs matched the three recorded training realizations. Recomputed mean and sample SD of both AP metrics for each winner.

| Detector | Frozen configuration | AP50 mean ± SD (%) | Successful optimizer steps across optimization seeds 1004, 2026, 3407 |
|---|---|---:|---|
| YOLOv8n | 6a6f202f905a | 80.902 ± 0.404 | 5119, 5118, 5119 |
| YOLO11n | f8dc05056ebd | 81.071 ± 0.678 | 5118, 5119, 5118 |
| RT-DETR-L | d512fd0c3e61 | 82.132 ± 0.499 | 5117, 5117, 5117 |
| Faster R-CNN | 9fabf0cf2dd5 | 84.423 ± 0.486 | 10098, 10099, 10099 |

The nominal epoch budget is common but optimization update counts differ substantially. Do not claim equal compute or equal optimizer-step counts. The selected YOLO11n differential configuration wins by about 0.019 pp over baseline; this is a numerical selection, not evidence of a statistically significant benefit.

## Integration checks

`prepare_valset.py`, `unified_evaluator.py`, `agrobench_metrics.py`, `analyze_training_seeds.py`, `paired_bootstrap.py`, `plot_final_results.py`, `generate_failure_cases.py`, `generate_corruption_examples.py`, `generate_selection_guidelines.py`, and `plot_severity_trajectories.py` are byte-identical to the uploaded v2 sources. All 625 scenario definitions (including identifiers and corruption seeds) compare equal between v2 and v3. Existing training adapter functions were preserved except for frozen configuration, output locations, initialization checks and provenance integration. Fresh seed choices were proposed previously, not chosen from performance. All output roots are distinct from v2. CLI dry runs generate 4 pilot training jobs, 12 final training jobs and 3 final evaluation jobs.

## Manuscript corrections

The recorded distribution versions are PyTorch `2.8.0.dev20250528+cu128`, Torchvision `0.22.0.dev20250528+cu128`, `opencv-python` `4.11.0.86`, NumPy `2.2.6`, and Ultralytics `8.3.173`. The prior draft's OpenCV 4.12.0 may refer to the imported runtime rather than distribution metadata; verify `cv2.__version__` locally before reporting runtime version. The 3.521 pp accuracy gap is optimization-stage validation, not independent test performance. Earlier claims of equal training computational budgets should be avoided.

## Limitations

The archive intentionally lacks dataset image and label bytes, actual selected and pretrained weights, and the separate DATASET_HASH.txt file. Thus actual local weight and image hashes cannot be independently verified here; the new local preflight and training gate enforce them. The entire GPU pipeline has not been executed in this sandbox. Local COCO tests and real validation-only smoke parity are mandatory. Nothing in this package changes or certifies the historical published results.
