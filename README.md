# Fine-Tuning YOLO for Robust, Real-Time Traffic-Sign Detection

This AI course project fine-tunes YOLOv8n and YOLO11n for traffic-sign detection on GTSDB. The experiments measure the effects of COCO pretraining and augmentation on detection accuracy, robustness, and inference latency.

[Setup](#set-up-another-machine) · [Training Studio](#run-the-model-training-studio) · [Experiment design](#experiment-design) · [Evaluation](#evaluation-and-reporting) · [Results](#results) · [Task routing](#task-routing)

## Set up another machine

The locked setup uses 64-bit Windows, Python 3.12, and CUDA 12.8 PyTorch. Install Git, Python 3.12, and `uv` on the new machine. For GPU use, install a compatible NVIDIA driver. Run these commands in PowerShell from the directory where you want the clone.

```powershell
git clone https://github.com/FelixCao-5727/cs_gy_6613_yolo_final.git
cd cs_gy_6613_yolo_final
uv sync --locked --python 3.12
uv run --locked python scripts/check_runtime.py
```

Run the rest of the commands from the folder containing `pyproject.toml`. If `uv` cannot find Python 3.12, pass the full path to `python.exe` as `--python`. The runtime smoke test uses GPU 0. For CPU-only use, skip that test and pass `--device cpu` to the pipeline commands that accept a device. In Studio, set `device = "cpu"` under `[training]` in the selected config.

## Run the Model Training Studio

On Windows, run the launcher from the repository root. It starts Studio and opens the default browser. Keep the terminal open while using Studio.

```powershell
py "model training studio.py"
```

You can also start Studio directly from PowerShell and open the address it prints.

```powershell
uv run --locked python -m traffic_signs studio
```

Studio tries port 8769 first and requests a free port if it is occupied or reserved by Windows. The default configuration runs **E4-revised** and **E5-revised**. The dashboard and **Graph viewer** also display locally available E1–E5 and pilot results. To operate Studio with another experiment plan, pass `--config` before `studio`.

The GPU-labeled **E4-revised** and **E5-revised** entries show published curves and benchmarks from the checked-in results bundles. The entries labeled **Local** show training on this machine. Graph viewer lists paper runs first and shows seeds with saved epoch data.

To request a free port every time, add `--port 0`. To require a specific port, pass its number with `--port`.

### Train and recover a run

1. On a fresh clone, [prepare GTSDB](#run-the-experiment-pipeline) before starting training. Select an **Experiment** and a **Seed** to see its settings and saved progress. Enable **Show unrun experiments** to select an experiment that has yet to start.
2. Click **Start training** to train its configured seeds. Use **Follow active run** to track the current seed. Training logs are written to `studio-training.log` under the selected config’s `training.output`.
3. To pause, click **Pause** and wait for **Checkpoint saved** before restarting the computer. After reboot, reopen Studio with the same configuration and click **Resume**. **Stop training** ends the job and can discard the current epoch.

Pause checkpoints preserve completed epochs, model and optimizer state, and early-stopping history. If training was interrupted, **Resume** can use Ultralytics’ last saved epoch when its training checkpoint is available. Work done after that save is repeated. Resume recreates the data loader, so later batches and augmentations can differ from an uninterrupted run.

### Compare runs

In **Graph viewer**, check the seeds in the **Test runs** sidebar and choose a **Curve**. The graph opens empty, and the table shows the selected metric by epoch for each checked seed. The dashboard shows held-out benchmarks after [evaluation produces `metrics.json`](#check-evaluation-data-and-model-performance).

Endfield is the default theme. The theme button switches between Endfield and Studio, and your browser remembers your choice. Endfield’s scrolling banner shows job status, GPU readings, and estimated time remaining across the active experiment’s seeds. Early stopping can shorten the estimate. The banner’s pause control freezes the scroll while its readings continue to update.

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

After checking the smoke run, train and evaluate one experiment at a time.

```powershell
uv run --locked python -m traffic_signs train --experiment E1
uv run --locked python -m traffic_signs evaluate --experiment E1
uv run --locked python -m traffic_signs report --experiment E1
```

Without `--experiment`, `train` picks the first unfinished experiment in the TOML. It stops after that experiment's configured seeds finish. Add `--seed 42` to train a single repeat. Pass `--device cpu` or a single CUDA index to `baseline`, `train`, or `evaluate`. Set the shared batch size in the TOML before launching the core runs if the 1280 smoke run exceeds available GPU memory. Pass `--config path/to/experiments.toml` **before** the stage to use a different configuration. Use a different `training.output` for settings changes. To resume a run paused in Studio from the command line, use the original configuration with `train --experiment <id> --resume <seed>`. To retry a failed run without a pause checkpoint, move its incomplete seed folder out of the experiment directory and run the same command. Completed runs are skipped when the settings match. Smoke weights are stored apart from regular checkpoints and are excluded from evaluation.

The Excel log at `runs/gtsdb/train/<experiment>/results.xlsx` refreshes after each seed finishes and again when test evaluation completes. The **Runs**, **Epochs**, and **Benchmarks** sheets record the run status, training measurements, and held-out results. To rebuild the file from saved results, close it in Excel and run `uv run --locked python -m traffic_signs export-excel --experiment E1`.

### Train and benchmark on TT100K

Place the official annotated `tt100k_2021.zip` in `data/raw/tt100k/`. The TT100K configuration fine-tunes YOLOv8n and YOLO11n separately from the GTSDB runs, using TT100K's sign categories. Preparation takes a seeded validation split from the official training list and keeps annotated scenes from the official test list. It excludes IDs with missing annotation records and removes training-side overlap with the test set. The optional no-sign downloads are outside this configuration.

```powershell
uv run --locked python -m traffic_signs --config configs/tt100k.toml prepare
uv run --locked python -m traffic_signs --config configs/tt100k.toml train --experiment E4
uv run --locked python -m traffic_signs --config configs/tt100k.toml train --experiment E5
uv run --locked python -m traffic_signs --config configs/tt100k.toml evaluate
uv run --locked python -m traffic_signs --config configs/tt100k.toml report
```

Find the prepared scenes and split manifest in `data/processed/tt100k/` and the clean benchmarks in `runs/tt100k/`. Compare the two architectures within each dataset because the label sets differ.

## Experiment design

### Final no-fog GTSDB experiments

The final configuration uses the original GTSDB split, 1280 px inputs, seeds 42, 123, and 2026, a 200-epoch cap, and 30-epoch early-stopping patience. Training uses FP32 with `workers=0`. Outputs go to `runs/gtsdb-revised-final/`.

| Run | COCO initialization | Augmentation |
| --- | --- | --- |
| `E4-revised` | YOLOv8n | Enhanced brightness, contrast, blur, and geometry |
| `E5-revised` | YOLO11n | Same enhanced recipe as `E4-revised` |

Compare original E3 with final `E4-revised` for augmentation and final `E4-revised` with final `E5-revised` for architecture. Use matched seeds and the same evaluation settings. Fog and rain are held out from fine-tuning and included in test evaluation. Use original E1 and E2 for the transfer-learning comparison.

The pilot configuration, `configs/experiments-revised.toml`, uses a 60-epoch cap and patience 15, with outputs under `runs/gtsdb-revised/`. Use the pilot to confirm training speed after removing fog, check that losses and validation mAP improve, and estimate the full run time from recent seconds per epoch. A validation curve that is still rising at the pilot cap supports keeping the longer budget.

Start each final experiment in [Training Studio](#run-the-model-training-studio), or use these commands from the repository root. The optional smoke command runs one epoch on a subset and stores its output under `smoke/`.

```powershell
$revised = 'configs/experiments-revised-final.toml'
uv run --locked python -m traffic_signs --config $revised plan
uv run --locked python -m traffic_signs --config $revised train --experiment E4-revised --seed 42 --smoke
uv run --locked python -m traffic_signs --config $revised train --experiment E4-revised
uv run --locked python -m traffic_signs --config $revised train --experiment E5-revised
uv run --locked python -m traffic_signs --config $revised evaluate
uv run --locked python -m traffic_signs --config $revised report
```

The report writes per-seed metrics, summary statistics, and matched E4/E5 mAP differences to `runs/gtsdb-revised-final/report/`. The `results.xlsx` workbook in each experiment's training folder contains epoch timing and test benchmarks.

The final **E4-revised (RTX 4060)** results cover seeds 42, 123, and 2026. Clean test mAP@50–95 averaged 0.8805 with a sample standard deviation of 0.0069. See the [RTX 4060 results bundle](docs/results/e4-revised/README.md).

### Original GTSDB experiments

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

### Set up another experiment

Copy the closest template in `configs/` into the local config directory. Set a new `training.output` under `runs/` so the checkpoints and reports have their own location. Keep `data.prepared` pointed at the dataset you intend to use. Run `prepare` with the selected config if that dataset still needs to be converted.

```powershell
New-Item -ItemType Directory -Force configs/local | Out-Null
Copy-Item configs/experiments.toml configs/local/gtsdb-960.toml
```

For a 960-pixel comparison with E4, set the copied config's `training.output` to `runs/gtsdb-960` and add this experiment table at the end. Keep the default seeds to compare matched repeats. Add `optional = true` only for variants you plan to run explicitly through the CLI. The studio lists the configured core runs.

```toml
[experiments.E6]
model = "weights/yolov8n.pt"
augmentation = "enhanced"
imgsz = 960
```

Check the selected config with `plan`, then launch Training Studio with it.

```powershell
$experimentConfig = 'configs/local/gtsdb-960.toml'
uv run --locked python -m traffic_signs --config $experimentConfig plan
uv run --locked python -m traffic_signs --config $experimentConfig studio
```

In [Training Studio](http://127.0.0.1:8769/), enable **Show unrun experiments**, select **E6**, and click **Start training**. Use **Seed** to inspect individual repeats. After training finishes, evaluate the experiment from a second terminal.

```powershell
uv run --locked python -m traffic_signs --config configs/local/gtsdb-960.toml evaluate --experiment E6
```

### Model checklist

- [x] **YOLOv8n from scratch (E1).** All three GTSDB training seeds completed with `yolov8n.yaml` and augmentation set to `none`.
- [ ] **COCO-pretrained YOLOv8n (E2–E4).** Check that `weights/yolov8n.pt` exists and select the intended augmentation recipe.
- [ ] **COCO-pretrained YOLO11n (E5).** Check that `weights/yolo11n.pt` exists and use the same enhanced recipe as E4 for the architecture comparison.
- [ ] For another model, add an experiment table with its model definition or pretrained checkpoint path, augmentation recipe, and any image-size override. Verify it appears in `plan` and run a CLI smoke check with `train --experiment <id> --seed 42 --smoke` before launching the full run from the studio.
- [ ] For each comparison, use the same dataset split and seed list. Check for `run.json` and `weights/best.pt` after training, then verify the evaluation produces `metrics.json` for each completed seed.

## Evaluation and reporting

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

### Submit experiment results in a pull request

Put a results bundle under `docs/results/<experiment>/` and link it in the PR description. Reviewers should be able to check the reported numbers and load the curves without rerunning training.

- [ ] Include a results `README.md` with the experiment ID, whether the run is final or a pilot, the config used, model and initialization, augmentation, input size, epoch cap and patience, dataset split, and seed list. Mark any unfinished seeds explicitly and leave them out of the final aggregate.
- [ ] For each completed seed, include the original `results.csv` from `<output>/train/<experiment>/seed-<seed>/` under `training/seed-<seed>/results.csv`. Keep every recorded epoch and the original headers. Studio uses this file for the training loss, validation loss, and validation mAP curves.
- [ ] For each evaluated seed, include `<output>/evaluation/<experiment>/seed-<seed>/metrics.json` and `validation_thresholds.csv`. Identify the evaluation split, threshold selection protocol, benchmark hardware, and inference precision in the results README. State which evaluation outputs are pending for a training-only PR.
- [ ] For a complete multi-seed experiment, include the generated `per_seed.csv` and `summary.csv` so readers can check both individual runs and the cross-seed mean and sample standard deviation. Include the generated report plots or Excel workbook if the PR uses them.
- [ ] Document how to restore the epoch CSVs and evaluation JSON under the config’s `training.output` directory. In a fresh checkout, start Studio with the matching config, open **Graph viewer**, and check that each published seed displays its curves. See the [E4-revised example](docs/results/e4-revised/README.md#view-the-curves-in-studio).

Commit only the exported results and documentation. Keep datasets, checkpoints, logs, caches, and machine-specific `run.json` files in the local run directory.

## Results

Final E3 results and complete epoch histories for seeds 42, 123, and 2026 are available in [the E3 results bundle](docs/results/e3/README.md). Clean test mAP50–95 was 0.8946 ± 0.0164 (mean ± sample SD).


### Experiment 1 results

E1 trained YOLOv8n from random initialization, with augmentation disabled, at 1280 px on GTSDB. The split contains 480 training scenes, 120 validation scenes, and 300 held-out test scenes. All three seeds completed training with a 200-epoch cap and 30-epoch early-stopping patience.

| Seed | Epochs run | Peak validation epoch | Peak validation mAP50–95 | Final train loss | Final validation loss | Training time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 200 | 175 | 63.33% | 0.906 | 3.212 | 126.0 min |
| 123 | 182 | 152 | 57.21% | 0.970 | 3.221 | 121.2 min |
| 2026 | 163 | 133 | 57.12% | 1.033 | 3.500 | 120.8 min |

Peak validation mAP50–95 averaged **59.22%** across the three seeds, with a sample standard deviation of **3.56 percentage points**. Each loss is the sum of box, classification, and distribution focal losses at the final recorded epoch. The epoch histories are saved locally in `runs/gtsdb/train/E1/seed-*/results.csv` and the **Epochs** sheet of `runs/gtsdb/train/E1/results.xlsx`.

The pipeline evaluated each seed's `best.pt` on the 300 clean test scenes, which contain 361 annotated signs. Clean test mAP50–95 averaged **62.38%** with a sample standard deviation of **3.15 percentage points**.

| Seed | Test mAP50 | Test mAP50–95 | Tuned small-sign recall | p95 latency (ms) | Checkpoint (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 42 | 79.28% | 65.91% | 64.17% | 18.98 | 6.07 |
| 123 | 74.44% | 59.82% | 55.00% | 19.05 | 6.07 |
| 2026 | 76.06% | 61.43% | 49.17% | 19.47 | 6.06 |
| **Mean** | **76.59%** | **62.38%** | **56.11%** | **19.17** | **6.07** |

Validation selected a confidence threshold of 0.20 and an NMS IoU threshold of 0.45 for all three seeds. Mean test F1 was 79.39% at the default thresholds and 79.43% at the tuned thresholds. The latency benchmark used PyTorch FP32, batch size 1, 10 warm-up images, and 100 timed images per seed on an NVIDIA GeForce RTX 4060 Laptop GPU. Each checkpoint had 3,011,628 model parameters.

| Synthetic test condition | Mean mAP50–95 | Drop from clean (percentage points) |
| --- | ---: | ---: |
| Reduced brightness | 36.71% | 25.68 |
| Gaussian blur | 59.14% | 3.24 |
| Fog | 37.63% | 24.75 |
| Rain | 62.32% | 0.06 |

The per-seed test metrics are saved locally in `runs/gtsdb/evaluation/E1/seed-*/metrics.json`. The generated tables and plots are in `runs/gtsdb/report/E1-seeds-42_123_2026/`.

### Experiment 2 results

E2 fine-tuned COCO-pretrained YOLOv8n, with augmentation disabled, at 1280 px on the same GTSDB split as E1. All three seeds stopped early under the 30-epoch patience.

| Seed | Epochs run | Peak validation epoch | Peak validation mAP50–95 |
| --- | ---: | ---: | ---: |
| 42 | 96 | 66 | 80.08% |
| 123 | 133 | 103 | 80.36% |
| 2026 | 161 | 131 | 81.86% |

Peak validation mAP50–95 averaged **80.77%**. Clean test mAP50–95 averaged **87.04%** with a sample standard deviation of **0.60 percentage points**.

| Seed | Test mAP50 | Test mAP50–95 | Tuned small-sign recall | p95 latency (ms) | Checkpoint (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 42 | 96.87% | 86.38% | 90.83% | 14.85 | 6.04 |
| 123 | 97.34% | 87.19% | 91.67% | 13.73 | 6.04 |
| 2026 | 97.19% | 87.55% | 90.00% | 12.86 | 6.04 |
| **Mean** | **97.13%** | **87.04%** | **90.83%** | **13.81** | **6.04** |

Validation selected a confidence threshold of 0.20 and an NMS IoU threshold of 0.45 for all three seeds. Mean test F1 was 95.53% at the default thresholds and 95.28% at the tuned thresholds. The E2 latency benchmark used PyTorch FP32, batch size 1, 10 warm-up images, and 100 timed images per seed on an NVIDIA GeForce RTX 5070 Laptop GPU. E1 latency was measured on an RTX 4060 Laptop GPU. Each checkpoint had 3,011,628 model parameters.

| Synthetic test condition | Mean mAP50–95 | Drop from clean (percentage points) |
| --- | ---: | ---: |
| Reduced brightness | 62.00% | 25.04 |
| Gaussian blur | 77.92% | 9.12 |
| Fog | 45.32% | 41.72 |
| Rain | 85.83% | 1.21 |

The per-seed test metrics are saved locally in `runs/gtsdb/evaluation/E2/seed-*/metrics.json`. The generated tables and plots are in `runs/gtsdb/report/E2-seeds-42_123_2026/`.

### Experiment 4 revised results (RTX 5070 Laptop GPU)

E4-revised fine-tuned COCO-pretrained YOLOv8n with the `enhanced-no-fog` augmentation (brightness, contrast, blur, and geometry) at 1280 px, using `configs/experiments-revised-final.toml`. This run repeats E4-revised on the RTX 5070 Laptop GPU used for E5-revised, so the two experiments can be compared on one machine. The earlier RTX 4060 Laptop GPU run is in [`docs/results/e4-revised/`](docs/results/e4-revised/README.md). All three seeds stopped early under the 30-epoch patience.

| Seed | Epochs run | Peak validation epoch | Peak validation mAP50–95 | Training time (h) |
| --- | ---: | ---: | ---: | ---: |
| 42 | 105 | 75 | 85.69% | 1.06 |
| 123 | 118 | 88 | 85.38% | 1.20 |
| 2026 | 159 | 129 | 86.75% | 1.62 |

Peak validation mAP50–95 averaged **85.94%**. Clean test mAP50–95 averaged **88.40%** with a sample standard deviation of **0.29 percentage points**.

| Seed | Test mAP50 | Test mAP50–95 | Tuned small-sign recall | p95 latency (ms) | Checkpoint (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 42 | 98.49% | 88.15% | 95.83% | 12.83 | 6.05 |
| 123 | 99.02% | 88.72% | 95.00% | 19.23 | 6.05 |
| 2026 | 98.15% | 88.33% | 95.83% | 17.99 | 6.05 |
| **Mean** | **98.55%** | **88.40%** | **95.56%** | **16.68** | **6.05** |

Validation selected an NMS IoU threshold of 0.45 for all three seeds, with a confidence threshold of 0.50 for seeds 42 and 123 and 0.10 for seed 2026. Mean test F1 was 96.83% at the default thresholds and 97.08% at the tuned thresholds. The latency benchmark used PyTorch FP32, batch size 1, 10 warm-up images, and 100 timed images per seed on an NVIDIA GeForce RTX 5070 Laptop GPU. Each checkpoint had 3,011,628 model parameters.

| Synthetic test condition | Mean mAP50–95 | Drop from clean (percentage points) |
| --- | ---: | ---: |
| Reduced brightness | 65.90% | 22.50 |
| Gaussian blur | 84.83% | 3.56 |
| Fog | 56.19% | 32.21 |
| Rain | 87.74% | 0.65 |

Fog and rain were held out from training.

E4-revised and E5-revised were both trained and benchmarked on the same GPU, so their matched seeds can be compared directly. The differences are computed from unrounded values.

| Seed | E4-revised (YOLOv8n) test mAP50–95 | E5-revised (YOLO11n) test mAP50–95 | Difference (percentage points) |
| --- | ---: | ---: | ---: |
| 42 | 88.15% | 89.48% | +1.33 |
| 123 | 88.72% | 88.89% | +0.17 |
| 2026 | 88.33% | 89.39% | +1.07 |
| **Mean** | **88.40%** | **89.25%** | **+0.86** |

YOLO11n scored higher on every matched seed with 14% fewer parameters (2,590,620 against 3,011,628). Three seeds are too few to call the 0.86-point mean difference conclusive (paired t-test, p ≈ 0.13). Mean latency was 11.83 ms for E4-revised and 12.98 ms for E5-revised; the gap comes from one slower E5-revised benchmark (seed 42, 16.0 ms), and the other two E5-revised seeds measured 11.5 and 11.4 ms. The per-seed epoch histories, evaluation metrics, summary tables, and matched differences are in [`docs/results/e4-revised-rtx5070/`](docs/results/e4-revised-rtx5070/README.md).

### Experiment 5 revised results

E5-revised fine-tuned COCO-pretrained YOLO11n with the `enhanced-no-fog` augmentation (brightness, contrast, blur, and geometry) at 1280 px, using `configs/experiments-revised-final.toml`. All three seeds stopped early under the 30-epoch patience.

| Seed | Epochs run | Peak validation epoch | Peak validation mAP50–95 | Training time (h) |
| --- | ---: | ---: | ---: | ---: |
| 42 | 198 | 168 | 87.30% | 2.61 |
| 123 | 116 | 86 | 85.43% | 1.25 |
| 2026 | 170 | 140 | 86.87% | 1.83 |

Peak validation mAP50–95 averaged **86.53%**. Clean test mAP50–95 averaged **89.25%** with a sample standard deviation of **0.32 percentage points**.

| Seed | Test mAP50 | Test mAP50–95 | Tuned small-sign recall | p95 latency (ms) | Checkpoint (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 42 | 98.68% | 89.48% | 96.67% | 22.74 | 5.32 |
| 123 | 99.02% | 88.89% | 95.00% | 15.27 | 5.31 |
| 2026 | 98.83% | 89.39% | 95.83% | 14.64 | 5.31 |
| **Mean** | **98.85%** | **89.25%** | **95.83%** | **17.55** | **5.31** |

Validation selected an NMS IoU threshold of 0.45 for all three seeds, with a confidence threshold of 0.25 for seed 42 and 0.50 for seeds 123 and 2026. Mean test F1 was 96.23% at the default thresholds and 97.53% at the tuned thresholds. The latency benchmark used PyTorch FP32, batch size 1, 10 warm-up images, and 100 timed images per seed on an NVIDIA GeForce RTX 5070 Laptop GPU. Each checkpoint had 2,590,620 model parameters.

| Synthetic test condition | Mean mAP50–95 | Drop from clean (percentage points) |
| --- | ---: | ---: |
| Reduced brightness | 67.74% | 21.51 |
| Gaussian blur | 84.75% | 4.50 |
| Fog | 56.03% | 33.22 |
| Rain | 88.36% | 0.89 |

Fog and rain were held out from training. The per-seed test metrics are saved locally in `runs/gtsdb-revised-final/evaluation/E5-revised/seed-*/metrics.json`. The generated tables and plots are in `runs/gtsdb-revised-final/report/E5-revised-seeds-42_123_2026/`.

## Run inference

From the repository root, replace `C:/path/to/image.jpg` with a local image or video path. The examples save annotated outputs under `runs/predict/`.

```powershell
$env:YOLO_CONFIG_DIR = Join-Path (Get-Location) '.ultralytics'
New-Item -ItemType Directory -Force (Join-Path $env:YOLO_CONFIG_DIR 'Ultralytics') | Out-Null
uv run --locked yolo detect predict model=weights/yolov8n.pt 'source=C:/path/to/image.jpg' device=0 imgsz=640 project=runs/predict name=yolov8n
uv run --locked yolo detect predict model=weights/yolo11n.pt 'source=C:/path/to/image.jpg' device=0 imgsz=640 project=runs/predict name=yolo11n
```

## Project files

Paths are relative to the repository root. For coding agents, start with [AGENTS.md](AGENTS.md).

| File | Contents |
| --- | --- |
| [`weights/yolov8n.pt`](weights/yolov8n.pt) | YOLOv8n COCO-pretrained detection checkpoint |
| [`weights/yolo11n.pt`](weights/yolo11n.pt) | YOLO11n COCO-pretrained detection checkpoint |
| [`pyproject.toml`](pyproject.toml), [`uv.lock`](uv.lock) | Runtime dependencies and exact resolved versions |
| [`scripts/check_runtime.py`](scripts/check_runtime.py) | GPU inference smoke test for both checkpoints |
| [`scripts/download_weights.ps1`](scripts/download_weights.ps1) | Retrieves missing checkpoints from the official release |
| [`configs/experiments.toml`](configs/experiments.toml) | Dataset, training, evaluation, and experiment settings |
| [`configs/experiments-revised-final.toml`](configs/experiments-revised-final.toml) | Final no-fog E4 and E5 runs with the original training budget |
| [`configs/experiments-revised.toml`](configs/experiments-revised.toml) | Separate 60-epoch GTSDB pilot |
| [`traffic_signs.py`](traffic_signs.py), [`project_runtime.py`](project_runtime.py) | CLI entry point, shared configuration, and file helpers |
| [`tests/`](tests/) | Pipeline and Studio regression tests |
| [`YOLO final project phases and steps.xlsx`](docs/YOLO%20final%20project%20phases%20and%20steps.xlsx) | Course project plan |
| [`final_project_template.tex`](docs/final_project_template.tex) | Overleaf report template |

Both checkpoints are included in a Git clone and come from the [Ultralytics v8.3.0 assets release](https://github.com/ultralytics/assets/releases/tag/v8.3.0). They predict COCO classes. The traffic-sign models will come from fine-tuning.

## Task routing

Use the same [experiment config](configs/) for each stage. In the table, `<output>` is the config's `training.output` directory.

| Task | Start here | Reads | Writes or serves |
| --- | --- | --- | --- |
| Download or prepare a dataset | [Dataset code](dataset_preparation/) | Dataset settings and the archive under `data/raw/` | GTSDB archive and prepared YOLO files under `data/processed/` |
| Train or resume | [Training and recovery](training/) | Prepared `data.yaml`, model weights, and the saved checkpoint for resume | `<output>/train/<experiment>/seed-<seed>/` |
| Evaluate a trained model | [Evaluation code](evaluation/) | Prepared test split and each seed's `weights/best.pt` | `<output>/evaluation/<experiment>/seed-<seed>/metrics.json` |
| Summarize results | [Report code](reporting/summary.py) | Saved per-seed `metrics.json` files | Tables and plots under `<output>/report/` |
| Export an Excel log | [Excel exporter](reporting/excel_log.py) | Saved training records, available evaluation metrics, and the [workbook template](reporting/assets/templates/training_log_template.xlsx) | `<output>/train/<experiment>/results.xlsx` |
| Submit experiment results | [Results PR checklist](#submit-experiment-results-in-a-pull-request) | Per-seed epoch histories, evaluation artifacts, and summary tables | `docs/results/<experiment>/` |
| Launch Training Studio | [Python launcher](model%20training%20studio.py) | Locked Python environment and the default Studio config | Opens the dashboard in the default browser |
| Work on the Training Studio | [Server, pages, and assets](studio/) | Experiment config and training and evaluation files | Dashboard at `/` and graph viewer at `/graphs` |

