# Evidence inventory

| Directory | Contents |
|---|---|
| evaluation/{4517,6029,7919} | Original master_results.csv, summary_overall.csv, summary_per_model.csv (family results), clean and robustness rankings, plus public experiment metadata |
| training/{model}_seed{seed} | Original common validation, optimizer and augmentation histories, available loss or results CSVs and public selection metadata |
| optimization | Original phase D ranking and public derivatives of the remaining optimization evidence |
| manifests | Original V2 archive checksum records, to be used against the extracted dataset |
| provenance | Exact frozen configuration, also present beside the source |

Every file containing .public. in its name is a derivative with local paths replaced by [LOCAL_PATH_REMOVED]. These derivatives are not byte-identical historical records. Embedded digests still describe their original targets. The unchanged historical source manifest covers seven private optimization files omitted here.

Master CSV prediction paths identify excluded files. Neither those paths nor redacted checkpoint paths are downloadable assets. Checkpoints and raw predictions are excluded for size and scope. The historical default multi-run loader requires raw predictions even for seed summaries. Bootstrap and failure analysis require predictions, and visual cases also require images. Fresh inference and device timing require selected checkpoints and data. Selection guidelines additionally need latency results. Dataset images, model binaries, temporary files and private material are excluded.
