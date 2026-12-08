"""Convert the annotated TT100K 2021 release into YOLO format."""

import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image

from project_runtime import file_sha256, project_path, write_csv, write_json
from .gtsdb import normalized_box, write_dataset_yaml


def prepare(config):
    options = config["data"]
    source = project_path(options["archive"])
    root = project_path(options["prepared"])
    archive_hash = file_sha256(source)
    if root.exists():
        existing = json.loads((root / "dataset.json").read_text(encoding="utf-8"))
        if existing["archive_sha256"] != archive_hash or existing["split_seed"] != options["split_seed"]:
            raise ValueError(f"Prepared dataset differs from the configured source or split seed: {root}")
        print(f"Using prepared TT100K at {root}")
        return

    root.parent.mkdir(parents=True, exist_ok=True)
    prefix = "tt100k_2021/"
    with ZipFile(source) as archive, TemporaryDirectory(dir=root.parent) as temp:
        annotations = json.loads(archive.read(prefix + "annotations_all.json"))
        classes = sorted(annotations["types"])
        class_ids = {name: index for index, name in enumerate(classes)}
        images = annotations["imgs"]
        official = {split: set(archive.read(f"{prefix}{split}/ids.txt").decode().split()) for split in ("train", "test")}
        overlap = official["train"] & official["test"]
        # A matching ID or identical ZIP member CRC and size in the test split takes precedence.
        test_signatures = set()
        for image_id in official["test"]:
            entry = archive.getinfo(f"{prefix}test/{image_id}.jpg")
            test_signatures.add((entry.CRC, entry.file_size))
        development = []
        duplicated = 0
        for image_id in sorted((official["train"] - overlap) & images.keys()):
            entry = archive.getinfo(f"{prefix}train/{image_id}.jpg")
            if (entry.CRC, entry.file_size) in test_signatures:
                duplicated += 1
            else:
                development.append(image_id)
        random.Random(options["split_seed"]).shuffle(development)
        validation_size = len(development) // 5
        assignments = {
            "train": sorted(development[validation_size:]),
            "val": sorted(development[:validation_size]),
            "test": sorted(official["test"] & images.keys()),
        }
        stage = Path(temp) / "dataset"
        manifest = []
        invalid_boxes = 0
        for split, image_ids in assignments.items():
            image_dir = stage / "images" / split
            label_dir = stage / "labels" / split
            image_dir.mkdir(parents=True)
            label_dir.mkdir(parents=True)
            official_split = "test" if split == "test" else "train"
            for image_id in image_ids:
                if not image_id.isascii() or not image_id.isdecimal():
                    raise ValueError(f"Invalid TT100K image ID {image_id!r}")
                jpeg = archive.read(f"{prefix}{official_split}/{image_id}.jpg")
                image_path = image_dir / f"{image_id}.jpg"
                image_path.write_bytes(jpeg)
                with Image.open(image_path) as image:
                    width, height = image.size
                labels = []
                for obj in images[image_id]["objects"]:
                    box = obj["bbox"]
                    x1, y1 = max(0, box["xmin"]), max(0, box["ymin"])
                    x2, y2 = min(width, box["xmax"]), min(height, box["ymax"])
                    if x1 >= x2 or y1 >= y2:
                        invalid_boxes += 1
                        continue
                    category, x, y, w, h = normalized_box((x1, y1, x2, y2, class_ids[obj["category"]]), width, height)
                    labels.append(f"{category} {x:.9f} {y:.9f} {w:.9f} {h:.9f}\n")
                unique = list(dict.fromkeys(labels))
                (label_dir / f"{image_id}.txt").write_text("".join(unique), encoding="utf-8")
                manifest.append({"frame": image_path.name, "split": split, "signs": len(unique)})
            print(f"Prepared {split}: {len(image_ids)} images", flush=True)
        write_dataset_yaml(stage / "data.yaml", root, names=classes)
        write_csv(stage / "split_manifest.csv", manifest)
        write_json(stage / "dataset.json", {
            "dataset": "TT100K 2021", "archive_sha256": archive_hash, "split_seed": options["split_seed"],
            "images": {split: len(image_ids) for split, image_ids in assignments.items()},
            "excluded_missing_annotation": {split: len(ids - images.keys()) for split, ids in official.items()},
            "overlapping_ids": len(overlap), "duplicate_train_images": duplicated, "invalid_boxes": invalid_boxes,
        })
        stage.rename(root)
