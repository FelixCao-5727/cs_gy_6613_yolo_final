# E4-revised results (RTX 5070 Laptop GPU run)

These are final `E4-revised` runs for seeds 42, 123, and 2026, trained and benchmarked on an NVIDIA GeForce RTX 5070 Laptop GPU, the same machine as the [E5-revised bundle](../e5-revised/README.md). They are a separate training run from the [E4-revised bundle](../e4-revised/README.md), which was trained and benchmarked on an RTX 4060 Laptop GPU. This run exists so that E4-revised and E5-revised can be compared on one machine, including latency. It is not the separate 60-epoch pilot configured in `configs/experiments-revised.toml`. Training used `configs/experiments-revised-final.toml`: a 200-epoch cap, 30-epoch early-stopping patience, 1280 px inputs, COCO-pretrained YOLOv8n, and the enhanced no-fog augmentation recipe. The runs used the original GTSDB split of 480 training, 120 validation, and 300 test images. All three seeds stopped early and were evaluated on the same 300-image test split. Fog and rain were excluded from fine-tuning and included in robustness evaluation.

## Clean test results

| Seed | mAP@50 | mAP@50–95 | Default test F1 | Tuned test F1 | Small-sign recall |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 0.9849 | 0.8815 | 0.9624 | 0.9739 | 0.9750 |
| 123 | 0.9902 | 0.8872 | 0.9688 | 0.9765 | 0.9667 |
| 2026 | 0.9815 | 0.8833 | 0.9738 | 0.9621 | 0.9417 |
| Mean ± sample SD | 0.9855 ± 0.0044 | 0.8840 ± 0.0029 | 0.9683 ± 0.0057 | 0.9708 ± 0.0077 | 0.9611 ± 0.0173 |

The default test F1 uses confidence 0.25 and NMS IoU 0.7. The tuned test F1 uses the confidence and NMS IoU selected on validation data for each seed: confidence 0.50 for seeds 42 and 123 and 0.10 for seed 2026, with NMS IoU 0.45 for all three. Small-sign recall in this table is at the default thresholds. The tuned-threshold recall quoted in the main README (0.9583, 0.9500, and 0.9583) is under `test_operating_points.tuned` in each seed's metrics JSON.

## Robustness and speed

Robustness values are mAP@50–95 on the indicated corrupted test images. Latency was measured with PyTorch FP32 on an NVIDIA GeForce RTX 5070 Laptop GPU over 100 images, the same GPU and settings as the E5-revised bundle, so latency and FPS can be compared between these two bundles.

| Seed | Brightness | Blur | Fog | Rain | Mean latency (ms) | p95 latency (ms) | FPS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 0.6485 | 0.8460 | 0.5596 | 0.8767 | 10.9 | 12.8 | 91.5 |
| 123 | 0.6636 | 0.8544 | 0.5736 | 0.8826 | 12.2 | 19.2 | 81.7 |
| 2026 | 0.6648 | 0.8446 | 0.5524 | 0.8729 | 12.3 | 18.0 | 81.1 |

## Comparison with E5-revised on the same GPU

The differences are E5-revised minus E4-revised for matched seeds, computed from the unrounded values in [`paired_differences.csv`](paired_differences.csv).

| Seed | E4-revised mAP@50–95 | E5-revised mAP@50–95 | Difference |
| ---: | ---: | ---: | ---: |
| 42 | 0.8815 | 0.8948 | +0.0133 |
| 123 | 0.8872 | 0.8889 | +0.0017 |
| 2026 | 0.8833 | 0.8939 | +0.0107 |
| Mean | 0.8840 | 0.8925 | +0.0086 |

E5-revised scored higher on all three matched seeds. With three seeds, the mean difference is not statistically conclusive (paired t-test, t = 2.44, p ≈ 0.13). Mean latency was 11.83 ms for E4-revised and 12.98 ms for E5-revised. The gap comes from one E5-revised benchmark (seed 42, 16.0 ms); the other two E5-revised seeds measured 11.5 and 11.4 ms, within the E4-revised range, so these runs do not show a latency difference between the two models.

## Artifacts

- [`per_seed.csv`](per_seed.csv) and [`summary.csv`](summary.csv) contain the reported metrics and cross-seed summary.
- [`paired_differences.csv`](paired_differences.csv) contains the matched-seed mAP@50–95 differences from the combined E4-revised and E5-revised report.
- [`metrics/`](metrics/) contains the complete evaluation JSON for each seed.
- [`thresholds/`](thresholds/) contains the validation confidence/NMS threshold grids for each seed.
- [`training/`](training/) contains the original epoch history for all three seeds. Seeds 42, 123, and 2026 finished after 105, 118, and 159 epochs, respectively.
- [`results.xlsx`](results.xlsx) contains the run summaries, epoch histories, and benchmark metrics.

## View the curves in Studio

Run these commands from a fresh checkout. They restore the saved curves and benchmark data to the output paths used by the final config.

```powershell
$bundle = 'docs/results/e4-revised-rtx5070'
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

This bundle and [`docs/results/e4-revised/`](../e4-revised/README.md) restore to the same `E4-revised` paths, so Studio shows whichever bundle was restored last. Restore one of the two at a time.
