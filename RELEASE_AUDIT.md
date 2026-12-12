# Release audit • v1.3.0

Scope covers the release working tree, corresponding historical implementation, recorded final runs, selected model files, histories, raw prediction fingerprints and V2 archive. Original experiment storage was read-only. Line references below refer to scripts_ajse_v3 unless marked as previous root files.

| Severity | Location | Effect and resolution |
|---|---|---|
| Critical | benchmark_protocol.py 7–10, 14–15 and SOURCE_SHA256SUMS.txt 7 | The candidate pointed to a different dataset, training and result tree. Restored historical bytes to avoid data substitution. |
| Critical | frozen_training.py 49, 105, 120 and manifest 16 | Message and comment changes invalidated training provenance. Restored historical bytes. The manifest was left untouched. |
| Critical | provenance.py 6–10, 57–72, 79–86 | Source identity, absolute initial-weight paths and smoke parity restrict relocation. Preserve original records and use aggregate verification for public evidence. |
| High | benchmark_protocol.py 74–92 and validate_protocol.py 12–58 | Local absolute YAML and exact manifest required. Independent V2 installation and frozen validation tested. |
| High | preflight.py 11–25 and frozen_training_config.json 4–18, 44, 106, 204, 266 | Hardware, software, model and report hashes gate reproduction. Added checking and weight utilities. |
| High | frozen_training.py 224, 276–280, 368–371, 441–445 and train_ultralytics.py 36, train_faster_rcnn.py 173 | Wrappers delegate to the frozen implementation. Preserve historical packages, cache and device requirements. |
| High | run_experiment_stage.py 32–42, run_agrobench.py 35–45, unified_evaluator.py 13–16 | Smoke verification, batch, device and COCO backend are required. Documented exact execution gates. |
| High | validate_protocol.py 95–114, paired_bootstrap.py 69–82, analyze_training_seeds.py 19–37 | Missing raw predictions block default validation. Added separate aggregate verification with explicit limits. |
| Medium | benchmark_latency.py 26–55, generate_selection_guidelines.py 11, generate_failure_cases.py 28–33, generate_corruption_examples.py 28–29 | Timing, recommendations and figures require additional inputs. No final execution claims. |
| High | evidence CSVs on manifest lines 8, 10–13 starting at row 2, corrected_search_summary.json 65, winning_configurations.json 84 | Local paths disclosed workstation details. Excluded originals and provided labeled derivatives. The latter cannot pass preflight.py 23. |
| High | Previous root README.md 3, 20–40, 54–71, PUBLICATION_GUIDE.md 5–15, requirements.txt 1–9, environment.yml 6–17 | Earlier workflow, DOI and incomplete dependencies. Replaced root instructions and installation files. Historical README.md 3 is retained as evidence. |
| Medium | CITATION.cff 1–12, LICENSE 1–3, previously absent .zenodo.json and .gitignore | Added version and metadata, scoped third-party guidance and artifact exclusions. Confirm rights before distribution. |
| High | Previous examples/example_image/ and untracked implementation | Removed images and obsolete workflows from the candidate, retained local backups. Review the complete Git change inventory before staging. Existing Git history retains earlier files. |

The original source passed 37 of 37 checks. The candidate initially passed 35 and now passes 37 locally. The public archive intentionally contains 30 manifest targets. The remaining seven are listed in docs/REPRODUCTION.md. See RELEASE_TEST_REPORT.md for verification scope and PORTABILITY_REPORT.md for remaining constraints.
