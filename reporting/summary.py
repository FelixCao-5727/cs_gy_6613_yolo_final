import csv
import json
from statistics import mean, stdev

from project_runtime import project_path, write_csv
from training import run_dir, select_runs


PAIRED_COMPARISONS = (
    ("E1", "E2"), ("E2", "E3"), ("E3", "E4"), ("E4", "E5"), ("E3-640", "E3"),
    ("E3-revised", "E4-revised"), ("E4-revised", "E5-revised"),
)


def summarize(config, runs):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    output = project_path(config["training"]["output"])
    report = output / "report"
    core = {(name, seed) for name, seed, _ in select_runs(config, None, None)}
    selected = {(name, seed) for name, seed, _ in runs}
    if selected != core:
        names = sorted({name for name, _ in selected})
        seeds = sorted({seed for _, seed in selected})
        report = report / f"{'_'.join(names)}-seeds-{'_'.join(map(str, seeds))}"
    observations = []
    curves = []
    protocols = []
    for name, seed, _ in runs:
        source = output / "evaluation" / name / f"seed-{seed}" / "metrics.json"
        if not source.is_file():
            raise FileNotFoundError(f"Evaluate {name} seed {seed} first.")
        result = json.loads(source.read_text(encoding="utf-8"))
        clean, speed = result["clean"], result["benchmark"]
        protocols.append((result["evaluation"], speed["hardware"], speed["device"], speed["backend"], speed["precision"]))
        points = result["test_operating_points"]
        observations.append({
            "experiment": name, "seed": seed, "imgsz": result["imgsz"],
            "map50": clean["map50"], "map50_95": clean["map50_95"],
            "default_f1": points["default"]["f1"], "tuned_f1": points["tuned"]["f1"],
            "small_sign_recall": points["default"]["small_sign_recall"],
            "mean_ms": speed["mean_ms"], "p95_ms": speed["p95_ms"], "fps": speed["fps"],
            "parameters": speed["parameters"], "checkpoint_bytes": speed["checkpoint_bytes"],
            **{f"{condition}_map50_95": row["map50_95"] for condition, row in result["robustness"].items()},
            **{f"{condition}_drop": row["map50_95_drop"] for condition, row in result["robustness"].items()},
        })
        if name in {"E1", "E2"}:
            with (run_dir(config, name, seed) / "results.csv").open(newline="", encoding="utf-8") as stream:
                rows = [{key.strip(): value for key, value in row.items()} for row in csv.DictReader(stream)]
            curves.append((name, seed, rows))

    if any(protocol != protocols[0] for protocol in protocols):
        raise ValueError("Report inputs must use the same evaluation settings, device, and backend.")

    groups = {}
    for row in observations:
        groups.setdefault(row["experiment"], []).append(row)
    metrics = [field for field in observations[0] if field not in {"experiment", "seed"}]
    summary = []
    for name, rows in groups.items():
        for field in metrics:
            values = [row[field] for row in rows if row[field] is not None]
            summary.append({
                "experiment": name, "metric": field, "seeds": len(values),
                "mean": mean(values) if values else None,
                "sample_sd": stdev(values) if len(values) >= 2 else None,
            })
    lookup = {(row["experiment"], row["seed"]): row for row in observations}
    differences = []
    for first, second in PAIRED_COMPARISONS:
        for seed in sorted({row["seed"] for row in observations}):
            before, after = lookup.get((first, seed)), lookup.get((second, seed))
            if before and after:
                differences.append({"from": first, "to": second, "seed": seed, "map50_95_delta": after["map50_95"] - before["map50_95"]})

    report.mkdir(parents=True, exist_ok=True)
    write_csv(report / "per_seed.csv", observations)
    write_csv(report / "summary.csv", summary)
    write_csv(report / "paired_differences.csv", differences)

    fig, ax = plt.subplots(layout="constrained")
    for name, rows in groups.items():
        x, y = mean(row["mean_ms"] for row in rows), mean(row["map50_95"] for row in rows)
        ax.scatter(x, y, label=name)
    ax.set(xlabel="Mean batch-1 latency (ms)", ylabel="Clean mAP@50–95")
    ax.legend()
    fig.savefig(report / "accuracy_latency.png", dpi=180)
    plt.close(fig)

    conditions = [key.removesuffix("_drop") for key in observations[0] if key.endswith("_drop")]
    if conditions:
        fig, ax = plt.subplots(layout="constrained")
        width = 0.8 / len(groups)
        for index, (name, rows) in enumerate(groups.items()):
            centers = [position - 0.4 + (index + 0.5) * width for position in range(len(conditions))]
            drops = [mean(row[f"{condition}_drop"] for row in rows) for condition in conditions]
            ax.bar(centers, drops, width, label=name)
        ax.set_xticks(range(len(conditions)), conditions)
        ax.set_ylabel("Mean drop in mAP@50–95")
        ax.axhline(0, color="black", linewidth=0.7)
        ax.legend()
        fig.savefig(report / "robustness.png", dpi=180)
        plt.close(fig)

    example = next((row for row in observations if row["experiment"] == "E4"), observations[0])
    threshold_file = output / "evaluation" / example["experiment"] / f"seed-{example['seed']}" / "validation_thresholds.csv"
    with threshold_file.open(newline="", encoding="utf-8") as stream:
        scores = {(float(row["nms_iou"]), float(row["confidence"])): float(row["f1"]) for row in csv.DictReader(stream)}
    ious = sorted({iou for iou, _ in scores})
    confidences = sorted({confidence for _, confidence in scores})
    fig, ax = plt.subplots(layout="constrained")
    heatmap = ax.imshow([[scores[iou, confidence] for confidence in confidences] for iou in ious], vmin=0, vmax=1)
    ax.set_xticks(range(len(confidences)), confidences)
    ax.set_yticks(range(len(ious)), ious)
    ax.set(xlabel="Confidence threshold", ylabel="NMS IoU threshold", title=f"{example['experiment']}, seed {example['seed']}")
    fig.colorbar(heatmap, ax=ax, label="Validation F1")
    fig.savefig(report / "validation_thresholds.png", dpi=180)
    plt.close(fig)

    if curves:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        for name, seed, rows in curves:
            values = [float(row["metrics/mAP50-95(B)"]) for row in rows]
            axes[0].plot([int(row["epoch"]) for row in rows], values, label=f"{name} / {seed}")
            axes[1].plot([float(row["time"]) / 60 for row in rows], values)
        axes[0].set(xlabel="Epoch", ylabel="Validation mAP@50–95")
        axes[1].set(xlabel="Elapsed training time (min)", ylabel="Validation mAP@50–95")
        axes[0].legend()
        fig.savefig(report / "transfer_learning_curves.png", dpi=180)
        plt.close(fig)
    print(f"Wrote experiment tables and figures to {report}")
