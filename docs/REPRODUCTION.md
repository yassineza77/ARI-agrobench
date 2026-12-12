# Reproduction paths

Run commands from the project root in an isolated environment. The README provides the minimal aggregate workflow.

## General installation

```bash
python -m pip install -r environment/requirements-general.txt
python setup/check_environment.py
python -m unittest discover -s tests -v
```

Use a compatible torch and torchvision pair for the target platform. The unpinned list is a compatibility starting point. The checker verifies available historical entries, reports withheld evidence, imports dependencies and reports deviations. Passing general checks does not qualify the machine for historical training.

## Historical installation

Use Linux with GNU sha256sum, Python 3.10.12, the original CUDA 12.8 PyTorch and Torchvision wheels and an RTX 5080 on device 0. Use a separate environment for the following commands.

```bash
python -m pip install --find-links /path/to/historical-wheels -r environment/requirements-exact.txt
```

The first twelve package versions are frozen. Matplotlib, PyYAML, tqdm and ultralytics-thop are additional observed pins. This is not a transitive lockfile. Availability of nightly wheels remains unconfirmed. Stop if exact versions are unavailable.

Follow [dataset setup](DATASET.md), then choose online acquisition or offline import. Set TORCH_HOME consistently to keep the Torch Hub cache inside the checkout.

```bash
export TORCH_HOME="$PWD/.torch-cache"
python setup/download_pretrained_weights.py
# Offline alternative to the preceding acquisition command
# python setup/download_pretrained_weights.py --local /path/to/verified-files
python setup/download_pretrained_weights.py --check
```

The installer requests yolov8n.pt, yolo11n.pt and rtdetr-l.pt from [Ultralytics assets v8.3.0](https://github.com/ultralytics/assets/releases/tag/v8.3.0), the release used by the installed downloader. It requests [Faster R-CNN ResNet50 FPN](https://download.pytorch.org/models/fasterrcnn_resnet50_fpn_coco-258fb6c6.pth) from PyTorch. Offline input uses those same four basenames. Only bytes matching initial_weights_sha256 are accepted. Existing mismatched assets stop installation. Ultralytics files go into scripts_ajse_v2/ with a verified yolo11n.pt copy in scripts_ajse_v3/ for the AMP check. The fourth file goes under Torch Hub checkpoints. Do not substitute newer weights.

## Historical gates

A public checkout intentionally omits seven entries from SOURCE_SHA256SUMS.txt. For full historical verification, an authorized holder must privately supply those exact files under scripts_ajse_v3/evidence/ as named in manifest lines 8–13 and 15. The public derivatives cannot replace them. Without access, use aggregate verification. Never rewrite the manifest.

```bash
python setup/check_environment.py --strict
cd scripts_ajse_v3
sha256sum --strict -c SOURCE_SHA256SUMS.txt
python preflight.py
python -m unittest discover -v
```

Only after all gates pass, follow stages 1–3 in the historical [execution instructions](../scripts_ajse_v3/README.md). Ignore their original installation paths. Validate the 40-row smoke run before final training, inspect launcher dry runs before execution and keep pilots separate. Outputs go under Trains/runs/train_agro_v3_pilot/, Trains/runs/train_agro_v3/ and Benchmark_Results_v3/. Preserve exact run directories. Full evaluation and subsequent image-level analyses require substantial storage and GPU time. The public tables do not resume a historical run.
