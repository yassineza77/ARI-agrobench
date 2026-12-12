## v1.3.0

### Added

- Multi-seed training and robustness evaluation.
- Frozen architecture-specific training configurations.
- Exact D4 training augmentation.
- Unified COCO-based detector evaluation.
- Image-level prediction export.
- Paired image-level bootstrap analysis.
- Corruption parameter sensitivity analysis.
- Separate inference-latency benchmarking.
- Deployment-oriented detector-selection guidelines.
- Dataset, checkpoint, configuration, and source-code integrity verification.

### Changed

- Updated dataset configuration to support Version 2 of the Potato Late Blight Dataset.
- Standardized model checkpoint selection using validation mAP50.
- Standardized inference thresholds and maximum detection counts.
- Corrected the Relative Performance Drop calculation to use scenario-weighted average corrupted mAP.
- Replaced universal severity-based aggregation with corruption-specific parameter analysis.

### Fixed

- Atmospheric fog parameter handling.
- Unintended secondary JPEG compression during corrupted image storage.
- Framework-specific evaluation inconsistencies.
- Insufficient experimental provenance tracking.

### Experimental validation

- Four detector implementations.
- Three final training seeds.
- Twelve trained checkpoints.
- Nine corruption families.
- 624 corrupted scenarios and one clean condition.
- 7,500 detector-condition evaluations.
- 1,297,500 image-level inference instances.

### Backward compatibility

Previous versions remain available through GitHub release tags and version-specific Zenodo records. Results obtained using different dataset versions, training configurations, and evaluation implementations should not be treated as directly interchangeable.
