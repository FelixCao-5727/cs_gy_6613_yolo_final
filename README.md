# Fine-Tuning YOLO for Robust, Real-Time Traffic-Sign Detection

This AI course project uses GTSDB to compare training from scratch with COCO initialization, standard with enhanced augmentation, and YOLOv8n with YOLO11n. The pipeline configuration is the run specification for the revised design. The original course plan and Overleaf report template are included for reference.

## Project files

Paths are relative to the repository root.

| File | Contents |
| --- | --- |
| [`weights/yolov8n.pt`](weights/yolov8n.pt) | YOLOv8n COCO-pretrained detection checkpoint |
| [`weights/yolo11n.pt`](weights/yolo11n.pt) | YOLO11n COCO-pretrained detection checkpoint |
| [`pyproject.toml`](pyproject.toml), [`uv.lock`](uv.lock) | Runtime dependencies and exact resolved versions |
| [`scripts/check_runtime.py`](scripts/check_runtime.py) | GPU inference smoke test for both checkpoints |
| [`scripts/download_weights.ps1`](scripts/download_weights.ps1) | Retrieves missing checkpoints from the official release |
| [`configs/experiments.toml`](configs/experiments.toml) | Dataset, training, evaluation, and experiment settings |
| [`traffic_signs/`](traffic_signs/) | Collection, preparation, training, evaluation, and reporting pipeline |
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
$env:YOLO_CONFIG_DIR = Join-Path (Get-Location) '.ultralytics'
New-Item -ItemType Directory -Force (Join-Path $env:YOLO_CONFIG_DIR 'Ultralytics') | Out-Null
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

## Run the experiment pipeline

Run these stages from the repository root after `uv sync`. `plan` prints the 15 core runs. `download` fetches the [1.66 GB GTSDB archive from the University of Copenhagen](https://doi.org/10.17894/ucph.358970eb-0474-4d8f-90b5-3f124d9f9bc6). If you already have `FullIJCNN2013.zip`, place it in `data/raw/gtsdb/` and run `prepare`. The pipeline currently collects GTSDB. TT100K and Mapillary remain optional external benchmarks.

```powershell
uv run --locked python -m traffic_signs plan
uv run --locked python -m traffic_signs download
uv run --locked python -m traffic_signs prepare
uv run --locked python -m traffic_signs baseline
uv run --locked python -m traffic_signs train --experiment E4 --seed 42 --smoke
```

`prepare` verifies the archive checksum, keeps the official 300-scene test split, and selects 120 validation scenes from the 600 development scenes with split seed 42. It converts full scenes to PNG at their original dimensions, writes four-class YOLO labels (including empty label files for negatives), and saves `data.yaml`, `split_manifest.csv`, and class counts in `data/processed/gtsdb/`. `baseline` saves qualitative COCO predictions from validation scenes. The smoke run trains on 5% of the training split for one epoch and records runtime and GPU memory in `runs/gtsdb/smoke/`.

After checking the smoke run, train and evaluate the core matrix.

```powershell
uv run --locked python -m traffic_signs train
uv run --locked python -m traffic_signs evaluate
uv run --locked python -m traffic_signs report
```

Add `--experiment E4 --seed 42` to run a specific experiment and seed. Repeat either option to select several. Pass `--device cpu` or a single CUDA index to `baseline`, `train`, or `evaluate`. Set the shared batch size in the TOML before launching the core runs if the 1280 smoke run exceeds available GPU memory. Pass `--config path/to/experiments.toml` **before** the stage to use a different configuration. Use a different `training.output` for settings changes. To retry a failed run, move its incomplete seed folder out of the experiment directory and run the same command. Completed runs are skipped when the settings match. Smoke weights are stored apart from regular checkpoints and are excluded from evaluation.

### Experiment design

| Run | Model | Initialization | Augmentation |
| --- | --- | --- | --- |
| `E1` | YOLOv8n | Random | None |
| `E2` | YOLOv8n | COCO | None |
| `E3` | YOLOv8n | COCO | Standard |
| `E4` | YOLOv8n | COCO | Enhanced |
| `E5` | YOLO11n | COCO | Enhanced |

Each core configuration uses 1280 px, the same seeds (42, 123, 2026), and a 200-epoch cap with validation patience of 30 epochs. Standard augmentation applies brightness, scale, translation, and mosaic. Enhanced augmentation adds contrast, Gaussian blur, and fog to the geometric recipe. Flips are disabled. Synthetic rain is reserved for final testing. The architecture comparison measures the accuracy–latency trade-off between the two nano models.

For the optional resolution comparison, repeat E3 at 640 with the same three seeds and pair those results with E3 at 1280.

```powershell
uv run --locked python -m traffic_signs train --experiment E3-640
uv run --locked python -m traffic_signs evaluate --experiment E3-640
uv run --locked python -m traffic_signs report --experiment E3 --experiment E3-640
```

### Check evaluation data and model performance

From the repository root, count the scenes assigned to each split and list the results available locally.

```powershell
Import-Csv data/processed/gtsdb/split_manifest.csv |
    Group-Object split |
    Select-Object Name, Count

Get-ChildItem runs/gtsdb -Recurse -File -Include results.csv,metrics.json |
    Select-Object -ExpandProperty FullName
```

With the default configuration, expect **480 train, 120 val, and 300 test**. Validation scenes are used for checkpoint and threshold selection. The official test scenes are reserved for final evaluation. The local preview at `runs/gtsdb/data_qc.png`, when available, shows example images with their converted boxes. Files named `results.csv` under `smoke/` contain validation metrics from one-epoch checks.

Once full training finishes for an experiment and seed, evaluate its best checkpoint and read its test results. For example, use these commands for E4, seed 42.

```powershell
uv run --locked python -m traffic_signs evaluate --experiment E4 --seed 42
Get-Content runs/gtsdb/evaluation/E4/seed-42/metrics.json -Raw
```

| Field in `metrics.json` | Interpretation |
| --- | --- |
| `clean.map50_95` | Mean average precision across IoU thresholds 0.50–0.95 on clean test scenes. Higher is better. |
| `test_operating_points.tuned.small_sign_recall` | Fraction of signs up to 32 pixels on their original longer edge detected at the validation-selected thresholds. Higher is better. |
| `robustness.rain.map50_95_drop` | Clean mAP minus synthetic-rain mAP. A smaller drop indicates less degradation. |
| `benchmark.p95_ms` | 95th-percentile batch-1 latency in milliseconds. Lower is faster on the same hardware and backend. |

After all core evaluations finish, run `uv run --locked python -m traffic_signs report`. Compare the same three seeds across configurations using `per_seed.csv`, `summary.csv`, and `paired_differences.csv` in `runs/gtsdb/report/`.

### Outputs

| Local path | Contents |
| --- | --- |
| `runs/gtsdb/train/<experiment>/seed-<seed>/` | Checkpoints, epoch metrics, training settings, and peak CUDA memory |
| `runs/gtsdb/evaluation/<experiment>/seed-<seed>/validation_thresholds.csv` | Confidence and NMS IoU grid scored by validation F1 at matching IoU 0.5 |
| `runs/gtsdb/evaluation/<experiment>/seed-<seed>/metrics.json` | Clean AP, default and tuned test precision/recall/F1, test recall for signs up to 32 px on their original longer edge, per-corruption AP and drops, and FP32 batch-1 latency, FPS, parameters, and checkpoint size |
| `runs/gtsdb/report/` | Per-seed metrics, means and sample standard deviations, paired mAP differences, and plots for the Overleaf report. A selection of runs gets its own report subfolder. |

The evaluation uses a common low confidence cutoff for AP and freezes the validation-selected thresholds before testing. Latency includes preprocessing, prediction, and postprocessing with GPU synchronization after warmup. Image decoding is outside the timed interval. Benchmark results are comparable when they use the same machine and device. Use `runs/gtsdb/train/<experiment>/seed-<seed>/weights/best.pt` in the prediction commands for GTSDB inference. Set `imgsz` to the training resolution for a matching deployment setting. Dataset files, virtual environments, and generated runs stay local.
