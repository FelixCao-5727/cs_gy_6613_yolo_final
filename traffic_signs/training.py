import json
from time import perf_counter

from .common import file_sha256, project_path, write_json


def select_runs(config, experiments, seeds):
    variants = config["experiments"]
    names = experiments or [name for name, spec in variants.items() if not spec.get("optional")]
    seeds = seeds or config["training"]["seeds"]
    return [(name, seed, variants[name]) for name in dict.fromkeys(names) for seed in dict.fromkeys(seeds)]


def run_dir(config, name, seed, smoke=False):
    output = project_path(config["training"]["output"])
    return output / ("smoke" if smoke else "train") / name / f"seed-{seed}"


def select_training_runs(config, experiments, seeds, smoke=False):
    if experiments and len(set(experiments)) != 1:
        raise ValueError("Train accepts one experiment per invocation.")
    candidates = select_runs(config, experiments, seeds)
    if experiments:
        return candidates
    for name, seed, _ in candidates:
        directory = run_dir(config, name, seed, smoke)
        if not ((directory / "run.json").is_file() and (directory / "weights" / "best.pt").is_file()):
            return [run for run in candidates if run[0] == name]
    return []


def augmentation_options(profile):
    import albumentations as A

    args = dict(
        hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, degrees=0.0, translate=0.0,
        scale=0.0, shear=0.0, perspective=0.0, flipud=0.0, fliplr=0.0,
        mosaic=0.0, mixup=0.0, cutmix=0.0, copy_paste=0.0, close_mosaic=0,
    )
    if profile == "none":
        # An explicit empty list suppresses the built-in Albumentations defaults.
        return args, []
    if profile not in {"standard", "enhanced", "enhanced-no-fog"}:
        raise ValueError(f"Unknown augmentation profile {profile}")

    args.update(translate=0.10, scale=0.30, mosaic=0.50, close_mosaic=10)
    transforms = [A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0, p=0.25)]
    if profile != "standard":
        transforms = [
            A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.20, p=0.35),
            A.GaussianBlur(blur_limit=(3, 7), p=0.20),
        ]
        if profile == "enhanced":
            transforms.append(A.RandomFog(fog_coef_range=(0.10, 0.35), alpha_coef=0.08, p=0.15))
    return args, transforms


def train(config, runs, device, smoke=False):
    from .excel_log import refresh_excel_log
    import torch
    import ultralytics
    from ultralytics import YOLO

    options = config["training"]
    root = project_path(config["data"]["prepared"])
    metadata = root / "dataset.json"
    if not metadata.is_file():
        raise FileNotFoundError("Run prepare before train.")
    dataset = json.loads(metadata.read_text(encoding="utf-8"))
    for name, seed, spec in runs:
        directory = run_dir(config, name, seed, smoke)
        completed = directory / "run.json"
        checkpoint = directory / "weights" / "best.pt"
        augmentation, transforms = augmentation_options(spec["augmentation"])
        source = spec["model"]
        weights_hash = None
        if source.endswith(".pt"):
            checkpoint_source = project_path(source)
            if not checkpoint_source.is_file():
                raise FileNotFoundError(checkpoint_source)
            weights_hash = file_sha256(checkpoint_source)
            source = str(checkpoint_source)
        args = dict(
            data=str(root / "data.yaml"), imgsz=spec.get("imgsz", options["imgsz"]),
            epochs=1 if smoke else options["epochs"], patience=options["patience"],
            batch=options["batch"], workers=options["workers"], device=device,
            optimizer=options["optimizer"], lr0=options["lr0"], seed=seed,
            deterministic=True, pretrained=source.endswith(".pt"),
            fraction=0.05 if smoke else 1.0, amp=False, multi_scale=False,
            project=str(directory.parent), name=directory.name, exist_ok=True, **augmentation,
        )
        settings = {
            "experiment": name, "seed": seed, "model": spec["model"], "initial_weights_sha256": weights_hash,
            "augmentation": spec["augmentation"], "transforms": [repr(t) for t in transforms],
            "arguments": args, "dataset": dataset, "torch": torch.__version__,
            "ultralytics": ultralytics.__version__,
        }
        if completed.is_file() and checkpoint.is_file():
            previous = json.loads(completed.read_text(encoding="utf-8"))
            if previous["settings"] != settings:
                raise ValueError(f"Settings differ from completed run {directory}. Choose a new output directory.")
            print(f"Skipping completed run {name} seed {seed}")
            refresh_excel_log(config, name, smoke)
            continue

        # Claim the run directory so concurrent jobs cannot overwrite one another.
        try:
            directory.mkdir(parents=True, exist_ok=False)
        except FileExistsError as exc:
            raise FileExistsError(f"Run directory already exists at {directory}. Move the incomplete run before retrying.") from exc
        torch.manual_seed(seed)
        model = YOLO(source, task="detect")
        if device != "cpu":
            model.add_callback("on_train_start", lambda trainer: torch.cuda.reset_peak_memory_stats(trainer.device))
        started = perf_counter()
        model.train(**args, augmentations=transforms)
        elapsed = perf_counter() - started
        peak_mib = torch.cuda.max_memory_allocated(0) / 2**20 if device != "cpu" else None
        if not checkpoint.is_file():
            raise RuntimeError(f"Training did not produce {checkpoint}")
        write_json(completed, {"settings": settings, "elapsed_seconds": elapsed, "peak_cuda_mib": peak_mib})
        refresh_excel_log(config, name, smoke)
        print(f"Finished {name} seed {seed} in {elapsed:.1f}s, peak CUDA allocation {peak_mib} MiB")
