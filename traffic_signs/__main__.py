import argparse

from .common import DEFAULT_CONFIG, configure_runtime, load_config
from .data import download, prepare
from .training import select_runs


def main():
    parser = argparse.ArgumentParser(description="GTSDB collection, training and evaluation pipeline")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="Experiment TOML file")
    commands = parser.add_subparsers(dest="stage", required=True)
    commands.add_parser("download", help="Download the official GTSDB archive")
    commands.add_parser("prepare", help="Convert the local GTSDB archive into YOLO format")
    baseline_parser = commands.add_parser("baseline", help="Predict on validation images with COCO YOLOv8n")
    baseline_parser.add_argument("--device", help="GPU index or cpu")
    for stage, help_text in (
        ("plan", "List the selected experiment runs"),
        ("train", "Train selected models"),
        ("evaluate", "Evaluate completed runs"),
        ("report", "Compile results from completed evaluations"),
    ):
        command = commands.add_parser(stage, help=help_text)
        command.add_argument("--experiment", action="append", help="Experiment ID. Repeat to select multiple.")
        command.add_argument("--seed", action="append", type=int, help="Training seed. Repeat to select multiple.")
        if stage in {"train", "evaluate"}:
            command.add_argument("--device", help="GPU index or cpu")
        if stage == "train":
            command.add_argument("--smoke", action="store_true", help="One epoch on 5%% of training data, in a separate directory")
    args = parser.parse_args()
    config = load_config(args.config)
    configure_runtime()
    if args.stage == "download":
        download(config)
        return
    if args.stage == "prepare":
        prepare(config)
        return

    device = getattr(args, "device", None) or config["training"]["device"]
    if device != "cpu" and not device.isdecimal():
        parser.error("Device must be a single CUDA GPU index or cpu.")
    if args.stage == "baseline":
        from .evaluation import baseline

        baseline(config, device)
        return
    try:
        runs = select_runs(config, args.experiment, args.seed)
    except KeyError as exc:
        parser.error(f"Unknown experiment {exc}. Choose from {', '.join(config['experiments'])}.")
    if args.stage == "plan":
        for name, seed, spec in runs:
            print(name, f"seed={seed}", spec["model"], spec["augmentation"], f"imgsz={spec.get('imgsz', config['training']['imgsz'])}")
    elif args.stage == "train":
        from .training import train

        train(config, runs, device, args.smoke)
    elif args.stage == "evaluate":
        from .evaluation import evaluate

        evaluate(config, runs, device)
    elif args.stage == "report":
        from .reporting import summarize

        summarize(config, runs)


if __name__ == "__main__":
    main()
