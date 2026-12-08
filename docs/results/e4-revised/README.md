# E4-revised results

These are the final `E4-revised` runs, not the separate 60-epoch pilot configured in `configs/experiments-revised.toml`. Training used the final config's 200-epoch cap, 30-epoch early-stopping patience, 1280 px inputs, COCO-pretrained YOLOv8n, and the enhanced no-fog augmentation recipe. All three seeds were evaluated on the same 300-image GTSDB test split. Fog and rain were excluded from fine-tuning and included in robustness evaluation.

## Clean test results

| Seed | mAP@50 | mAP@50–95 | Default test F1 | Tuned test F1 | Small-sign recall |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 0.9826 | 0.8817 | 0.9489 | 0.9696 | 0.9417 |
| 123 | 0.9800 | 0.8731 | 0.9603 | 0.9669 | 0.9333 |
| 2026 | 0.9779 | 0.8867 | 0.9604 | 0.9697 | 0.9417 |
| Mean ± sample SD | 0.9802 ± 0.0024 | 0.8805 ± 0.0069 | 0.9566 ± 0.0066 | 0.9687 ± 0.0016 | 0.9389 ± 0.0048 |

The default test F1 uses confidence 0.25 and NMS IoU 0.7. The tuned test F1 uses the confidence and NMS IoU selected on validation data for each seed.

## Robustness and speed

Robustness values are mAP@50–95 on the indicated corrupted test images. Latency was measured with PyTorch FP32 on an NVIDIA GeForce RTX 4060 Laptop GPU over 100 images.

| Seed | Brightness | Blur | Fog | Rain | Mean latency (ms) | p95 latency (ms) | FPS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 0.6447 | 0.8436 | 0.5588 | 0.8741 | 23.9 | 26.8 | 41.8 |
| 123 | 0.6242 | 0.8317 | 0.5007 | 0.8619 | 25.9 | 30.9 | 38.6 |
| 2026 | 0.6714 | 0.8561 | 0.6108 | 0.8777 | 35.6 | 40.0 | 28.1 |

## Artifacts

- [`per_seed.csv`](per_seed.csv) and [`summary.csv`](summary.csv) contain the reported metrics and cross-seed summary.
- [`metrics/`](metrics/) contains the complete evaluation JSON for each seed.
- [`thresholds/`](thresholds/) contains the validation confidence/NMS threshold grids for each seed.
- [`training/`](training/) contains the original epoch history for all three seeds. Seeds 42, 123, and 2026 finished after 92, 75, and 167 epochs, respectively.
- [`results.xlsx`](results.xlsx) contains the run summaries, epoch histories, and benchmark metrics.

## View the curves in Studio

Run these commands from a fresh checkout. They restore the saved curves and benchmark data to the output paths used by the final config.

```powershell
$bundle = 'docs/results/e4-revised'
$output = 'runs/gtsdb-revised-final'
foreach ($seed in 42, 123, 2026) {
    $trainingRun = "$output/train/E4-revised/seed-$seed"
    $evaluationRun = "$output/evaluation/E4-revised/seed-$seed"
    New-Item -ItemType Directory -Force -Path $trainingRun, $evaluationRun | Out-Null
    Copy-Item -LiteralPath "$bundle/training/seed-$seed/results.csv" -Destination "$trainingRun/results.csv"
    Copy-Item -LiteralPath "$bundle/metrics/seed-$seed.json" -Destination "$evaluationRun/metrics.json"
    Copy-Item -LiteralPath "$bundle/thresholds/seed-$seed.csv" -Destination "$evaluationRun/validation_thresholds.csv"
}
uv run --locked python -m traffic_signs --config configs/experiments-revised-final.toml studio
```

Open **Graph viewer**, check the seeds under **E4-revised**, and select a curve. The archived files provide the saved curves and metrics. Training resumes and model inference require the separately stored checkpoints.
