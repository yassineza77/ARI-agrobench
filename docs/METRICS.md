# Reading the evaluation tables

AP50 is single-class bounding-box average precision at IoU 0.50. AP50–95 averages over ten thresholds from 0.50 to 0.95 in steps of 0.05. TorchMetrics uses pycocotools with detection limits 1, 10 and 100. Descriptive precision and recall use confidence ≥ 0.25 and one-to-one same-class matches at IoU ≥ 0.50. That confidence cutoff does not define AP.

Compute each quantity separately for a model and training seed. Let C be clean AP50, A the arithmetic mean of the 624 corrupted AP50 values, and F the mean AP50 for one family.

- Scenario retention equals scenario AP50 / C. Family ARI equals F / C.
- Overall ARI is the mean of the nine family ARIs. Retention is uncapped.
- Average corrupted mAP is A. Relative drop in percent is 100 × (1 − A / C). Nonpositive C is rejected.
- mCE equals 100 times the mean across families of (1 − F) / (1 − corresponding YOLOv8n family mean). A missing or near-zero denominator (≤ 1e-12) makes mCE undefined.

The README averages per-seed statistics. Training-seed variation and paired image resampling answer different questions. The latter requires raw image-level records. Timing columns in the master files do not establish performance on embedded devices.
