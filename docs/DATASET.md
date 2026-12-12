# Installing Potato Late Blight Dataset Version 2

Obtain the Version 2 distribution from the dataset author and extract Potato_Late_Blight_Dataset_v2.zip into a separate empty directory. 
Zarrouk, yassine (2026), “Potato Late Blight Dataset with Source-Image-Aware 70-15-15 Split for YOLO Object Detection”, Mendeley Data, V3, doi: 10.17632/84h5sg8dbc.3, url: https://data.mendeley.com/datasets/84h5sg8dbc/3

The extraction root must contain data.yaml, DATASET_HASH.txt, SHA256SUMS.txt and the three split directories. Each split contains images/ and labels/ with matching numeric stems, 416 × 416 images and single-class YOLO annotations for Late Blight.

| Split | Images | Boxes | Use                                   |
|-------|-------:|------:|---------------------------------------|
| train | 807    | 1,151 | Fitting                               |
| val   | 172    | 243   | Optimization and checkpoint selection |
| test  | 173    | 239   | Final scoring                         |

Run from the repository root with Python 3.10 or later, replacing the example path.

```bash
python setup/setup_dataset.py /path/to/extracted-v2 --dry-run
python setup/setup_dataset.py /path/to/extracted-v2
(cd scripts_ajse_v3 && python validate_protocol.py)
```

The installer checks the manifest against the frozen configuration, the hash record, complete inventory, every listed file including the portable YAML and each partition fingerprint. Extra files fail verification. It copies the verified dataset to data_70_15_15_corrected/ and writes a local YAML with an absolute root. Existing destinations are refused. The source stays unchanged.

The portable YAML digest applies to the extraction. The historical validator checks the installed YAML semantically and verifies image and annotation bytes. Run the validator with the full dependencies. After relocation, install into a fresh checkout so that the absolute root is correct. Keep data outside Git.
