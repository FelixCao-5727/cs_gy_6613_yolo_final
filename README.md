# Fine-Tuning YOLO for Robust, Real-Time Traffic-Sign Detection

This AI course project will use GTSDB to compare training from scratch with COCO initialization, standard with enhanced augmentation, and YOLOv8n with YOLO11n. The course planning workbook defines the experiment sequence and lists YOLOv8s as an optional comparison. The supplied Overleaf template will guide the final report.

## Runtime setup

The locked environment uses 64-bit Windows, Python 3.12, and PyTorch with CUDA 12.8 for NVIDIA GPUs. It includes Ultralytics for detection and Albumentations and OpenCV for image transformations. Ultralytics and Albumentations request different OpenCV distributions, so both are pinned to the same release. This setup uses the shared image-processing APIs.

From the repository root in PowerShell, with `uv` and Python 3.12 available:

```powershell
uv sync --locked --python 3.12
& .\scripts\download_weights.ps1
uv run --locked python scripts/check_runtime.py
```

Pass the full path to `python.exe` in `--python` if `uv` cannot find your Python 3.12 installation. Use the local `.venv` created by `uv`. The weights script downloads the official COCO-pretrained `yolov8n.pt` and `yolo11n.pt` from the [Ultralytics v8.3.0 assets release](https://github.com/ultralytics/assets/releases/tag/v8.3.0). The smoke check verifies imports and runs each checkpoint on one synthetic image on GPU 0.

## Dataset folders

| Dataset | Planned role | Raw data folder |
| --- | --- | --- |
| [German Traffic Sign Detection Benchmark (GTSDB)](https://github.com/houbensebastian/GermanTrafficSignBenchmarks) | Primary benchmark defined by the course plan | `data/raw/gtsdb/` |
| [Tsinghua–Tencent 100K (TT100K)](https://cg.cs.tsinghua.edu.cn/traffic-sign/) | Optional cross-dataset evaluation on Chinese road scenes | `data/raw/tt100k/` |
| [Mapillary Traffic Sign Dataset (MTSD)](https://arxiv.org/abs/1909.04422) | Optional cross-dataset evaluation on worldwide street imagery | `data/raw/mapillary_tsd/` |

Future GTSDB YOLO-format images, labels, and split metadata go under `data/processed/gtsdb/`. Dataset files, local checkpoint files, and model outputs are excluded from Git. The supplied planning workbook and Overleaf template are kept as local course materials.

The setup ends with the runtime smoke check and empty dataset directories. Dataset downloads, preprocessing, baseline evaluation, and training are subsequent work.
