# Portability and open issues

| Workflow | Available inputs | Remaining constraints |
|---|---|---|
| Public aggregate verification | Master tables, histories, public metadata, frozen metrics | Requires Python, NumPy and Pandas. Cannot recalculate detections or independently establish AP. |
| Dataset installation | Exact archive manifests and installer | Obtain V2 separately. Confirm the public V2 record before adding a dataset DOI. GNU sha256sum is needed for historical validation. |
| Initialization | Four frozen identities and offline/online installer | Only offline installation tested. Public download availability and historical wheel availability remain unverified. |
| Exact historical run | Source, frozen config, selection policy | Requires RTX 5080, CUDA 12.8, pinned packages, private winning report and further evidence for full manifest verification. |
| Relocated completed runs | Public selection metadata | Historical verification dereferences original absolute weight paths. Public derivatives do not resume runs. |
| Downstream analysis | Existing per-seed and per-family summaries | Full historical analysis needs excluded raw predictions, checkpoints, data or timing artifacts as applicable. |

A different accelerator or software stack requires a separate compatibility implementation and explicit parity assessment before scientific comparison. No hardware bypass was added. Linux is the target platform. No fresh cross-platform installation was tested. Validate third-party terms and review prior Git history before publishing the repository.
