import json
from functools import partial
from time import perf_counter

from project_runtime import file_sha256, project_path
from .recovery import atomic_json, atomic_write, paused_checkpoint, resume_checkpoint, worker_id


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


def train(config, runs, device, smoke=False, resume_seed=None):
    import psutil
    from filelock import FileLock

    job_id = worker_id(psutil.Process())
    recovery = None
    if resume_seed is not None:
        from .checkpoint_training import load_resume_state

        name, _, spec = runs[0]
        directory = run_dir(config, name, resume_seed)
        path = resume_checkpoint(directory)
        if path is None:
            raise FileNotFoundError(f"No resumable checkpoint found in {directory}.")
        recovery = load_resume_state(path)
        if "settings" in recovery:
            runs = [(name, seed, spec) for seed in recovery["seeds"]]
            device = recovery["settings"]["arguments"]["device"]
        else:
            seeds = [seed for _, seed, _ in runs]
            remaining = seeds[seeds.index(resume_seed):] if resume_seed in seeds else [resume_seed]
            runs = [(name, seed, spec) for seed in remaining]
            device = str(recovery["arguments"]["device"])

    root = project_path(config["data"]["prepared"])
    metadata = root / "dataset.json"
    if not metadata.is_file():
        raise FileNotFoundError("Run prepare before train.")
    dataset = json.loads(metadata.read_text(encoding="utf-8"))
    seeds = [seed for _, seed, _ in runs]
    for run in runs:
        name, seed, _ = run
        directory = run_dir(config, name, seed, smoke)
        directory.parent.mkdir(parents=True, exist_ok=True)
        # A process lock also protects an existing directory during recovery.
        with FileLock(directory.parent / f".{directory.name}.lock", timeout=0):
            state = recovery if seed == resume_seed else None
            if train_seed(config, run, device, smoke, job_id, seeds, dataset, state):
                return


def train_seed(config, run, device, smoke, job_id, seeds, dataset, recovery):
    import torch
    import ultralytics
    from ultralytics import YOLO

    from .checkpoint_training import CheckpointTrainer, TrainingPaused, save_pause_checkpoint
    from reporting.excel_log import refresh_excel_log

    name, seed, spec = run
    options = config["training"]
    root = project_path(config["data"]["prepared"])
    directory = run_dir(config, name, seed, smoke)
    completed = directory / "run.json"
    checkpoint = directory / "weights" / "best.pt"
    saved_pause = paused_checkpoint(directory)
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
        "arguments": args, "dataset": dataset, "torch": torch.__version__, "ultralytics": ultralytics.__version__,
    }
    if completed.is_file() and checkpoint.is_file():
        previous = json.loads(completed.read_text(encoding="utf-8"))
        if previous["settings"] != settings:
            raise ValueError(f"Settings differ from completed run {directory}. Choose a new output directory.")
        print(f"Skipping completed run {name} seed {seed}")
        refresh_excel_log(config, name, smoke)
        return False

    if recovery is None:
        try:
            directory.mkdir()
        except FileExistsError as exc:
            message = "Use Resume to continue from the saved checkpoint." if resume_checkpoint(directory) else (
                "Move the incomplete run before retrying."
            )
            raise FileExistsError(f"Run directory already exists at {directory}. {message}") from exc
    else:
        if "settings" in recovery and recovery["settings"] != settings:
            raise ValueError(f"Settings differ from the paused run {directory}. Restore its configuration before resuming.")
        if "arguments" in recovery:
            previous = recovery["arguments"]
            different = [key for key, value in args.items() if previous.get(key) != value]
            if [repr(t) for t in previous.get("augmentations") or []] != settings["transforms"]:
                different.append("augmentations")
            if previous["model"] not in {source, str(saved_pause), str(saved_pause.with_name("last.pt"))}:
                different.append("model")
            if different:
                raise ValueError(f"Checkpoint settings differ for {', '.join(different)}. Restore the run configuration.")
        history_path = directory / "results.csv"
        if not history_path.is_file() or history_path.read_bytes() != recovery["results"]:
            atomic_write(history_path, lambda stream: stream.write(recovery["results"]))
        if "best" in recovery:
            atomic_write(checkpoint, lambda stream: stream.write(recovery["best"]))

    atomic_json(directory / "worker.json", job_id)
    torch.manual_seed(seed)
    model = YOLO(str(recovery["path"]) if recovery else source, task="detect")
    elapsed_before = recovery["elapsed"] if recovery else 0.0

    def on_train_start(trainer):
        trainer.train_time_start -= elapsed_before
        if device != "cpu":
            torch.cuda.reset_peak_memory_stats(trainer.device)

    model.add_callback("on_train_start", on_train_start)
    if not smoke:
        model.add_callback("on_model_save", partial(
            save_pause_checkpoint, directory=directory, job_id=job_id, settings=settings, seeds=seeds,
        ))
    started = perf_counter()
    try:
        if recovery:
            model.train(trainer=CheckpointTrainer, resume=True, **args, augmentations=transforms)
        else:
            model.train(**args, augmentations=transforms)
    except TrainingPaused:
        print(f"Paused {name} seed {seed} at epoch {model.trainer.epoch + 1}. Checkpoint saved.", flush=True)
        return True

    elapsed = elapsed_before + perf_counter() - started
    peak_mib = torch.cuda.max_memory_allocated(0) / 2**20 if device != "cpu" else None
    if peak_mib is not None and recovery:
        peak_mib = max(peak_mib, recovery.get("peak_cuda_mib") or 0)
    if not checkpoint.is_file():
        raise RuntimeError(f"Training did not produce {checkpoint}")
    atomic_json(completed, {"settings": settings, "elapsed_seconds": elapsed, "peak_cuda_mib": peak_mib})
    saved_pause.unlink(missing_ok=True)
    refresh_excel_log(config, name, smoke)
    print(f"Finished {name} seed {seed} in {elapsed:.1f}s, peak CUDA allocation {peak_mib} MiB")
    return False
