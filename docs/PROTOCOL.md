# Frozen experimental protocol

The four detectors use optimization seeds 1004, 2026 and 3407. The selected configurations and initialization fingerprints are pinned in scripts_ajse_v3/frozen_training_config.json. Final training uses seeds 4517, 6029 and 7919 with 100 epochs, batch 8, 416-pixel inputs and balanced per-image permutations of the eight D4 transforms. Select highest validation AP50, then highest validation AP50–95, then earliest epoch. The one-epoch validation pilot uses seed 4517 and is excluded from final results. RT-DETR seeding does not guarantee bitwise repeatability.

| Family | Parameter configurations |
|---|---:|
| Frequency low-pass | 5 |
| Downsample and restore | 4 |
| Motion blur | 6 |
| Fog | 12 |
| JPEG | 5 |
| Cutout | 12 |
| Vignette | 2 |
| Posterization | 2 |
| Color cast | 4 |

The 52 configurations cross brightness factors 0.70, 1.00 and 1.18, blur settings 0 and 2, and noise settings 0 and 12.52. Each of the 624 corruptions uses seed 1004. The clean row carries seed 0. Severity indexes configurations within each family. See benchmark_protocol.py lines 24–49 for exact parameters, iteration order and scenario identifiers, and prepare_valset.py for the operators.

Each of 12 selected checkpoints sees all 625 conditions on the same 173 test images. Model comparisons share corrupted inputs. The common evaluator uses FP32, confidence 0.001, NMS IoU 0.60 where applicable, native limit 300 and COCO AP limit 100. The frozen evaluation uses cuda:0 and batch 8.
