import json
from pathlib import Path
from time import perf_counter

from project_runtime import project_path, write_csv, write_json
from training import run_dir
from .robustness import build_corruptions


def load_targets(root, split, stem, width, height):
    target_path = root / "labels" / split / f"{stem}.txt"
    targets = []
    for row in target_path.read_text(encoding="utf-8").splitlines():
        label, x, y, w, h = map(float, row.split())
        box = ((x - w / 2) * width, (y - h / 2) * height, (x + w / 2) * width, (y + h / 2) * height)
        targets.append((int(label), box))
    # Match Ultralytics' treatment of duplicate rows in the released annotations.
    return list(dict.fromkeys(targets))


def box_iou(first, second):
    ax, ay, bx, by = first
    cx, cy, dx, dy = second
    intersection = max(0, min(bx, dx) - max(ax, cx)) * max(0, min(by, dy) - max(ay, cy))
    union = (bx - ax) * (by - ay) + (dx - cx) * (dy - cy) - intersection
    return intersection / union if union > 0 else 0.0


def match_predictions(predictions, targets, match_iou, small_side):
    """Return scores with greedy one-to-one class-aware matches in confidence order."""
    remaining = set(range(len(targets)))
    small = {i for i, (_, (x1, y1, x2, y2)) in enumerate(targets) if max(x2 - x1, y2 - y1) <= small_side + 1e-5}
    matches = []
    for x1, y1, x2, y2, score, label in sorted(predictions, key=lambda row: -row[4]):
        candidates = [
            (box_iou((x1, y1, x2, y2), targets[i][1]), -i)
            for i in remaining if targets[i][0] == int(label)
        ]
        overlap, negative_index = max(candidates, default=(0.0, 0))
        matched = overlap >= match_iou
        index = -negative_index
        if matched:
            remaining.remove(index)
        matches.append((score, matched, matched and index in small))
    return matches, len(targets), len(small)


def threshold_metrics(rows, confidence):
    total_targets = sum(row[1] for row in rows)
    total_small = sum(row[2] for row in rows)
    accepted = [match for detections, _, _ in rows for match in detections if match[0] > confidence]
    tp = sum(match[1] for match in accepted)
    small_tp = sum(match[2] for match in accepted)
    precision = tp / len(accepted) if accepted else 0.0
    recall = tp / total_targets if total_targets else 0.0
    return {
        "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "small_sign_recall": small_tp / total_small if total_small else None,
        "small_signs": total_small, "true_positives": tp,
        "false_positives": len(accepted) - tp, "false_negatives": total_targets - tp,
    }


def predictions(model, root, split, settings, nms_iou, min_conf, options):
    source = root / "images" / split
    stream = model.predict(str(source), conf=min_conf, iou=nms_iou, stream=True, verbose=False, **settings)
    rows = []
    for result in stream:
        stem = Path(result.path).stem
        height, width = result.orig_shape
        targets = load_targets(root, split, stem, width, height)
        rows.append(match_predictions(
            result.boxes.data.cpu().tolist(), targets, options["match_iou"], options["small_sign_pixels"],
        ))
    return rows


def choose_thresholds(model, root, settings, options):
    grid = []
    for nms_iou in options["nms_iou_grid"]:
        rows = predictions(model, root, "val", settings, nms_iou, min(options["confidence_grid"]), options)
        for confidence in options["confidence_grid"]:
            grid.append({"confidence": confidence, "nms_iou": nms_iou, **threshold_metrics(rows, confidence)})
    selected = max(grid, key=lambda row: (row["f1"], row["recall"], -row["confidence"], -row["nms_iou"]))
    return selected, grid


def ap_metrics(model, data, settings, options, output, name):
    metrics = model.val(
        data=str(data), split="test", conf=options["ap_confidence"], iou=options["default_nms_iou"],
        project=str(output), name=name, exist_ok=True, plots=False, workers=0, **settings,
    )
    return {"map50": float(metrics.box.map50), "map50_95": float(metrics.box.map)}


def benchmark(model, root, settings, options):
    import cv2
    import numpy as np
    import torch

    frames = sorted(path for path in (root / "images" / "test").iterdir() if path.suffix in {".png", ".jpg"})
    count = options["benchmark_images"]
    warmup = options["warmup_images"]
    if len(frames) < count + warmup or count < 100 or warmup < 1:
        raise ValueError("Benchmark needs at least 100 timed images and separate warmup frames.")
    selected = [frames[index * len(frames) // (count + warmup)] for index in range(count + warmup)]
    args = dict(conf=options["default_confidence"], iou=options["default_nms_iou"], verbose=False, **settings)
    samples = []
    for index, path in enumerate(selected):
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot read image {path}")
        if index < warmup:
            model.predict(image, **args)
            continue
        if settings["device"] != "cpu":
            torch.cuda.synchronize()
        started = perf_counter()
        model.predict(image, **args)
        if settings["device"] != "cpu":
            torch.cuda.synchronize()
        samples.append((perf_counter() - started) * 1000)
    mean_ms = float(np.mean(samples))
    return {
        "mean_ms": mean_ms, "p95_ms": float(np.percentile(samples, 95)), "fps": 1000 / mean_ms,
        "timed_images": len(samples),
        "hardware": torch.cuda.get_device_name() if settings["device"] != "cpu" else "CPU",
        "device": settings["device"], "backend": "PyTorch", "precision": "FP32",
    }


def baseline(config, device):
    from ultralytics import YOLO

    root = project_path(config["data"]["prepared"])
    frames = sorted((root / "images" / "val").glob("*.png"))
    if not frames:
        raise FileNotFoundError("Run prepare before baseline.")
    selected = frames[::max(1, len(frames) // 8)][:8]
    output = project_path(config["training"]["output"]) / "baseline"
    model = YOLO(str(project_path("weights/yolov8n.pt")), task="detect")
    results = model.predict(
        [str(frame) for frame in selected], device=device, imgsz=config["training"]["imgsz"],
        project=str(output), name="E0-coco", exist_ok=True, save=True,
    )
    write_json(output / "E0-coco" / "baseline.json", {
        "purpose": "Qualitative COCO predictions. The COCO and GTSDB class sets differ.",
        "images": [frame.name for frame in selected],
        "detections_per_image": [len(result.boxes) for result in results],
    })


def evaluate(config, runs, device):
    from reporting.excel_log import refresh_excel_log
    from ultralytics import YOLO

    root = project_path(config["data"]["prepared"])
    dataset = json.loads((root / "dataset.json").read_text(encoding="utf-8"))
    options = config["evaluation"]
    output = project_path(config["training"]["output"]) / "evaluation"
    checkpoints = []
    for name, seed, _ in runs:
        directory = run_dir(config, name, seed)
        checkpoint = directory / "weights" / "best.pt"
        result = directory / "run.json"
        if not checkpoint.is_file() or not result.is_file():
            raise FileNotFoundError(f"Complete training first for {name} seed {seed}.")
        record = json.loads(result.read_text(encoding="utf-8"))
        if dataset != record["settings"]["dataset"]:
            raise ValueError(f"Prepared data does not match training for {name} seed {seed}.")
        checkpoints.append((name, seed, checkpoint, record["settings"]["arguments"]["imgsz"]))

    corrupted = list(build_corruptions(root, options["corruptions"], options["corruption_seed"]))
    for name, seed, checkpoint, imgsz in checkpoints:
        print(f"Evaluating {name} seed {seed} at {imgsz}px", flush=True)
        directory = output / name / f"seed-{seed}"
        directory.mkdir(parents=True, exist_ok=True)
        model = YOLO(str(checkpoint), task="detect")
        size = {"parameters": sum(p.numel() for p in model.model.parameters()), "checkpoint_bytes": checkpoint.stat().st_size}
        settings = dict(device=device, imgsz=imgsz, batch=1, half=False, save=False)
        selected, grid = choose_thresholds(model, root, settings, options)
        write_csv(directory / "validation_thresholds.csv", grid)
        clean = ap_metrics(model, root / "data.yaml", settings, options, directory, "clean")
        clean_operating_points = {}
        for tag, confidence, iou in (
            ("default", options["default_confidence"], options["default_nms_iou"]),
            ("tuned", selected["confidence"], selected["nms_iou"]),
        ):
            rows = predictions(model, root, "test", settings, iou, confidence, options)
            clean_operating_points[tag] = {"confidence": confidence, "nms_iou": iou, **threshold_metrics(rows, confidence)}
        robustness = {}
        for condition, data in corrupted:
            metrics = ap_metrics(model, data, settings, options, directory, condition)
            robustness[condition] = {**metrics, "map50_95_drop": clean["map50_95"] - metrics["map50_95"]}
        speed = {**benchmark(model, root, settings, options), **size}
        write_json(directory / "metrics.json", {
            "experiment": name, "seed": seed, "imgsz": imgsz, "evaluation": options,
            "clean": clean, "validation_selection": selected, "test_operating_points": clean_operating_points,
            "robustness": robustness, "benchmark": speed,
        })
        refresh_excel_log(config, name)
        print(f"Evaluated {name} seed {seed}: {directory / 'metrics.json'}")
