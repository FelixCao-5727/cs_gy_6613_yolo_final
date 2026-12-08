# E3: YOLOv8n with standard augmentation

E3 fine-tunes the COCO-pretrained YOLOv8n checkpoint on GTSDB with the project's standard augmentation profile. The profile uses brightness adjustment, translation, scale, and mosaic. Training uses image size 1280 and seeds 42, 123, and 2026.

The dataset split contains 480 training, 120 validation, and 300 held-out test scenes. Confidence and NMS thresholds are selected on validation data; the reported test metrics use the held-out test split.

## Aggregate results

Values below are mean and sample standard deviation across the three seeds.

| Metric | Mean ± sample SD |
| --- | ---: |
| Test mAP50 | 0.9854 ± 0.0022 |
| Test mAP50–95 | 0.8946 ± 0.0164 |
| Tuned F1 | 0.9620 ± 0.0154 |
| Small-sign recall | 0.9500 ± 0.0167 |
| Batch-1 P95 latency | 22.55 ± 0.96 ms |

Robustness mAP50–95 drops relative to clean test scenes were 0.2493 ± 0.0231 for brightness, 0.0853 ± 0.0115 for blur, 0.4236 ± 0.0265 for fog, and 0.0114 ± 0.0020 for rain.

## Files

- `report/summary.csv`: cross-seed means and sample standard deviations.
- `report/per_seed.csv`: metrics for each seed.
- `report/*.png`: accuracy/latency, robustness, and threshold-selection plots.
- `evaluation/seed-*/metrics.json`: detailed test metrics for each seed.
- `evaluation/seed-*/validation_thresholds.csv`: thresholds selected using validation data.

The trained checkpoints, source dataset, and generated dataset copies are not included in this results folder.

## Run configuration and reproducibility

These final runs use `configs/experiments.toml`, a 200-epoch cap, patience 30, batch size 2, and AdamW with initial learning rate 0.001. Seeds 42, 123, and 2026 recorded 74, 200, and 189 epochs respectively. The complete original epoch histories are archived in `training/seed-*/results.csv`.

Latency was measured on an NVIDIA GeForce RTX 3070 Ti Laptop GPU with PyTorch FP32, batch size 1, 10 warmup images and 100 timed images per seed. Compare latency across experiments using the same hardware and protocol.

## Restore curves in Studio

From the repository root, restore the archived files and start Studio with the original experiment configuration.

```powershell
$bundle = 'docs/results/e3'
foreach ($seed in 42, 123, 2026) {
    $train = "runs/gtsdb/train/E3/seed-$seed"
    $eval = "runs/gtsdb/evaluation/E3/seed-$seed"
    New-Item -ItemType Directory -Force $train, $eval | Out-Null
    Copy-Item "$bundle/training/seed-$seed/results.csv" "$train/results.csv"
    Copy-Item "$bundle/evaluation/seed-$seed/metrics.json" "$eval/metrics.json"
    Copy-Item "$bundle/evaluation/seed-$seed/validation_thresholds.csv" "$eval/validation_thresholds.csv"
}
uv run --locked python -m traffic_signs --config configs/experiments.toml studio
```

Open Graph viewer and select E3 seeds 42, 123, and 2026. Inference and resumed training require the separately stored trained checkpoints.
