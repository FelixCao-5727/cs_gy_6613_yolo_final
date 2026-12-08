# E5-revised results (RTX 5070 Laptop GPU benchmark)

These are the final `E5-revised` runs for seeds 42, 123, and 2026, not the separate 60-epoch pilot configured in `configs/experiments-revised.toml`. Training used `configs/experiments-revised-final.toml`: a 200-epoch cap, 30-epoch early-stopping patience, 1280 px inputs, COCO-pretrained YOLO11n, and the enhanced no-fog augmentation recipe. The runs used the original GTSDB split of 480 training, 120 validation, and 300 test images. All three seeds stopped early and were evaluated on the same 300-image test split. Fog and rain were excluded from fine-tuning and included in robustness evaluation.

## Clean test results

| Seed | mAP@50 | mAP@50–95 | Default test F1 | Tuned test F1 | Small-sign recall |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 0.9868 | 0.8948 | 0.9714 | 0.9714 | 0.9667 |
| 123 | 0.9902 | 0.8889 | 0.9649 | 0.9807 | 0.9667 |
| 2026 | 0.9883 | 0.8939 | 0.9506 | 0.9739 | 0.9583 |
| Mean ± sample SD | 0.9885 ± 0.0017 | 0.8925 ± 0.0032 | 0.9623 ± 0.0106 | 0.9753 ± 0.0048 | 0.9639 ± 0.0048 |

The default test F1 uses confidence 0.25 and NMS IoU 0.7. The tuned test F1 uses the confidence and NMS IoU selected on validation data for each seed: confidence 0.25 for seed 42 and 0.50 for seeds 123 and 2026, with NMS IoU 0.45 for all three. Small-sign recall in this table is at the default thresholds. The tuned-threshold recall quoted in the main README (0.9667, 0.9500, and 0.9583) is under `test_operating_points.tuned` in each seed's metrics JSON.

## Robustness and speed

Robustness values are mAP@50–95 on the indicated corrupted test images. Latency was measured with PyTorch FP32 on an NVIDIA GeForce RTX 5070 Laptop GPU over 100 images. The E4-revised bundle was measured on an RTX 4060 Laptop GPU, so latency and FPS are not comparable between the two bundles.

| Seed | Brightness | Blur | Fog | Rain | Mean latency (ms) | p95 latency (ms) | FPS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 0.6856 | 0.8574 | 0.5682 | 0.8904 | 16.0 | 22.7 | 62.5 |
| 123 | 0.6636 | 0.8408 | 0.5583 | 0.8809 | 11.5 | 15.3 | 87.0 |
| 2026 | 0.6830 | 0.8444 | 0.5545 | 0.8796 | 11.4 | 14.6 | 87.4 |

## Artifacts

- [`per_seed.csv`](per_seed.csv) and [`summary.csv`](summary.csv) contain the reported metrics and cross-seed summary.
- [`metrics/`](metrics/) contains the complete evaluation JSON for each seed.
- [`thresholds/`](thresholds/) contains the validation confidence/NMS threshold grids for each seed.
- [`training/`](training/) contains the original epoch history for all three seeds. Seeds 42, 123, and 2026 finished after 198, 116, and 170 epochs, respectively.
- [`results.xlsx`](results.xlsx) contains the run summaries, epoch histories, and benchmark metrics.

## View the curves in Studio

Run these commands from a fresh checkout. They restore the saved curves and benchmark data to the output paths used by the final config.

```powershell
$bundle = 'docs/results/e5-revised'
$output = 'runs/gtsdb-revised-final'
foreach ($seed in 42, 123, 2026) {
    $trainingRun = "$output/train/E5-revised/seed-$seed"
    $evaluationRun = "$output/evaluation/E5-revised/seed-$seed"
    New-Item -ItemType Directory -Force -Path $trainingRun, $evaluationRun | Out-Null
    Copy-Item -LiteralPath "$bundle/training/seed-$seed/results.csv" -Destination "$trainingRun/results.csv"
    Copy-Item -LiteralPath "$bundle/metrics/seed-$seed.json" -Destination "$evaluationRun/metrics.json"
    Copy-Item -LiteralPath "$bundle/thresholds/seed-$seed.csv" -Destination "$evaluationRun/validation_thresholds.csv"
}
uv run --locked python -m traffic_signs --config configs/experiments-revised-final.toml studio
```

Open **Graph viewer**, check the seeds under **E5-revised**, and select a curve. The archived files provide the saved curves and metrics. Training resumes and model inference require the separately stored checkpoints.
