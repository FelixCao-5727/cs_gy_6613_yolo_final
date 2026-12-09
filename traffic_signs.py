"""Reproducible GTSDB detection experiments."""

import argparse

from project_runtime import DEFAULT_CONFIG, configure_runtime, load_config
from dataset_preparation.gtsdb import download, prepare
from training import select_runs, select_training_runs


def main():
    parser = argparse.ArgumentParser(description="Traffic sign training and evaluation pipeline")
    parser.add_argument("--config", help="Experiment TOML file")
    commands = parser.add_subparsers(dest="stage", required=True)
    commands.add_parser("download", help="Download the official GTSDB archive")
    commands.add_parser("prepare", help="Convert the configured local archive into YOLO format")
    studio_parser = commands.add_parser("studio", help="Serve the local model training dashboard")
    studio_parser.add_argument(
        "--port", type=int,
        help="Local HTTP port. Defaults to 8769 with a free-port fallback. Use 0 for any free port.",
    )
    studio_parser.add_argument("--open-browser", action="store_true", help="Open Studio in the default browser")
    baseline_parser = commands.add_parser("baseline", help="Predict on validation images with COCO YOLOv8n")
    baseline_parser.add_argument("--device", help="GPU index or cpu")
    for stage, help_text in (
        ("plan", "List the selected experiment runs"),
        ("train", "Train selected models"),
        ("evaluate", "Evaluate completed runs"),
        ("report", "Compile results from completed evaluations"),
        ("export-excel", "Refresh Excel logs from saved training and evaluation data"),
    ):
        command = commands.add_parser(stage, help=help_text)
        help_text = "One experiment ID. Defaults to the first unfinished experiment." if stage == "train" else "Experiment ID. Repeat to select multiple."
        command.add_argument("--experiment", action="append", help=help_text)
        if stage != "export-excel":
            command.add_argument("--seed", action="append", type=int, help="Training seed. Repeat to select multiple.")
        if stage in {"train", "evaluate"}:
            command.add_argument("--device", help="GPU index or cpu")
        if stage == "train":
            command.add_argument("--smoke", action="store_true", help="One epoch on 5%% of training data, in a separate directory")
            command.add_argument("--resume", type=int, metavar="SEED", help="Continue the experiment from this seed's saved checkpoint")
        if stage == "export-excel":
            command.add_argument("--smoke", action="store_true", help="Export the smoke-test logs")
    args = parser.parse_args()
    config_path = args.config or (
        DEFAULT_CONFIG.with_name("experiments-revised-final.toml") if args.stage == "studio" else DEFAULT_CONFIG
    )
    config = load_config(config_path)
    if args.stage == "studio":
        from studio import serve

        serve(config_path, config, args.port, open_browser=args.open_browser)
        return

    configure_runtime()
    if args.stage == "download":
        download(config)
        return
    if args.stage == "prepare":
        prepare_dataset = prepare
        if config["data"].get("format") == "tt100k":
            from dataset_preparation.tt100k import prepare as prepare_tt100k

            prepare_dataset = prepare_tt100k
        prepare_dataset(config)
        return

    device = getattr(args, "device", None) or config["training"]["device"]
    if device != "cpu" and not device.isdecimal():
        parser.error("Device must be a single CUDA GPU index or cpu.")
    if args.stage == "baseline":
        from evaluation import baseline

        baseline(config, device)
        return
    try:
        if args.stage == "train":
            if args.resume is not None and (not args.experiment or args.smoke or args.seed):
                parser.error("Use --resume SEED with --experiment and without --seed or --smoke.")
            runs = select_training_runs(config, args.experiment, args.seed, args.smoke)
        else:
            runs = select_runs(config, args.experiment, getattr(args, "seed", None))
    except KeyError as exc:
        parser.error(f"Unknown experiment {exc}. Choose from {', '.join(config['experiments'])}.")
    except ValueError as exc:
        parser.error(str(exc))
    if args.stage == "plan":
        for name, seed, spec in runs:
            print(name, f"seed={seed}", spec["model"], spec["augmentation"], f"imgsz={spec.get('imgsz', config['training']['imgsz'])}")
    elif args.stage == "train":
        from training import train

        if not runs:
            print("All selected experiments are complete.")
            return
        train(config, runs, device, args.smoke, args.resume)
    elif args.stage == "evaluate":
        from evaluation import evaluate

        evaluate(config, runs, device)
    elif args.stage == "report":
        from reporting import summarize

        summarize(config, runs)
    elif args.stage == "export-excel":
        from reporting.excel_log import export_excel_log

        for name in dict.fromkeys(name for name, _, _ in runs):
            path = export_excel_log(config, name, args.smoke)
            print(f"Updated {path}" if path else f"No saved results for {name}")


if __name__ == "__main__":
    main()
