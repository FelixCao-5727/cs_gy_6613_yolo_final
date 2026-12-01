# Fine-Tuning YOLO for Robust, Real-Time Traffic-Sign Detection

This AI course project will use GTSDB to compare training from scratch with COCO initialization, standard with enhanced augmentation, and YOLOv8n with YOLO11n. The course planning workbook defines the experiment sequence and lists YOLOv8s as an optional comparison. The supplied Overleaf template will guide the final report.

## Project files

Paths are relative to the repository root.

| File | Contents |
| --- | --- |
| [`weights/yolov8n.pt`](weights/yolov8n.pt) | YOLOv8n COCO-pretrained detection checkpoint |
| [`weights/yolo11n.pt`](weights/yolo11n.pt) | YOLO11n COCO-pretrained detection checkpoint |
| [`pyproject.toml`](pyproject.toml), [`uv.lock`](uv.lock) | Runtime dependencies and exact resolved versions |
| [`scripts/check_runtime.py`](scripts/check_runtime.py) | GPU inference smoke test for both checkpoints |
| [`scripts/download_weights.ps1`](scripts/download_weights.ps1) | Retrieves missing checkpoints from the official release |
| [`YOLO final project phases and steps.xlsx`](YOLO%20final%20project%20phases%20and%20steps.xlsx) | Course project plan |
| [`final_project_template.tex`](final_project_template.tex) | Overleaf report template |

Both checkpoints are included in a Git clone and come from the [Ultralytics v8.3.0 assets release](https://github.com/ultralytics/assets/releases/tag/v8.3.0). They predict COCO classes. The traffic-sign models will come from fine-tuning.

## Set up another machine

The locked setup uses 64-bit Windows, Python 3.12, and CUDA 12.8 PyTorch. Install Git, Python 3.12, and `uv` on the new machine. For GPU use, install a compatible NVIDIA driver. Run these commands in PowerShell from the directory where you want the clone.

```powershell
git clone https://github.com/FelixCao-5727/cs_gy_6613_yolo_final.git
cd cs_gy_6613_yolo_final
uv sync --locked --python 3.12
uv run --locked python scripts/check_runtime.py
```

If `uv` cannot find Python 3.12, pass the full path to `python.exe` as `--python`. The smoke test uses GPU 0. For CPU-only use, skip that test and set `device=cpu` in the commands below.

## Run inference

From the repository root, replace `C:/path/to/image.jpg` with a local image or video path. The examples save annotated outputs under `runs/predict/`.

```powershell
uv run --locked yolo detect predict model=weights/yolov8n.pt 'source=C:/path/to/image.jpg' device=0 imgsz=640 project=runs/predict name=yolov8n
uv run --locked yolo detect predict model=weights/yolo11n.pt 'source=C:/path/to/image.jpg' device=0 imgsz=640 project=runs/predict name=yolo11n
```

## Dataset folders

| Dataset | Planned role | Raw data folder |
| --- | --- | --- |
| [German Traffic Sign Detection Benchmark (GTSDB)](https://github.com/houbensebastian/GermanTrafficSignBenchmarks) | Primary benchmark defined by the course plan | `data/raw/gtsdb/` |
| [Tsinghua–Tencent 100K (TT100K)](https://cg.cs.tsinghua.edu.cn/traffic-sign/) | Optional cross-dataset evaluation on Chinese road scenes | `data/raw/tt100k/` |
| [Mapillary Traffic Sign Dataset (MTSD)](https://arxiv.org/abs/1909.04422) | Optional cross-dataset evaluation on worldwide street imagery | `data/raw/mapillary_tsd/` |

Put raw archives and extracted source files in the corresponding `data/raw/` subfolder. The dataset directories are empty in a fresh clone.

## Fine-tune both models

Prepare GTSDB in [Ultralytics YOLO detection format](https://docs.ultralytics.com/datasets/detect/) under `data/processed/gtsdb/`. Put images in `images/train/` and `images/val/` and their matching labels in `labels/train/` and `labels/val/`. Keep an independent test split for final evaluation. Create `data/processed/gtsdb/data.yaml` with the actual dataset root and class IDs. For the course plan's four-class scheme, the YAML can look like this if your label conversion uses the same IDs.

```yaml
path: C:/path/to/cs_gy_6613_yolo_final/data/processed/gtsdb
train: images/train
val: images/val
test: images/test  # Remove this entry until a test split is ready.
names:
  0: prohibitory
  1: danger
  2: mandatory
  3: other
```

With the same dataset and splits on the new machine, run these example fine-tuning commands. Both start from the checked-in COCO weights and use the same settings. Lower `batch` for both runs if GPU memory is limited.

```powershell
uv run --locked yolo detect train model=weights/yolov8n.pt data=data/processed/gtsdb/data.yaml device=0 imgsz=640 epochs=50 batch=8 optimizer=AdamW lr0=0.001 seed=42 fliplr=0 flipud=0 project=runs/train name=yolov8n-gtsdb
uv run --locked yolo detect train model=weights/yolo11n.pt data=data/processed/gtsdb/data.yaml device=0 imgsz=640 epochs=50 batch=8 optimizer=AdamW lr0=0.001 seed=42 fliplr=0 flipud=0 project=runs/train name=yolo11n-gtsdb
```

Use the resulting `runs/train/<run-name>/weights/best.pt` as `model=` in the inference commands to predict the GTSDB classes. These examples use Ultralytics training defaults except where the commands specify overrides. The course experiment configurations and GTSDB preparation pipeline are still pending. Dataset files, virtual environments, and generated runs stay local.
