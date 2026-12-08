import csv
import json
from pathlib import Path, PurePosixPath
import random
import re
import shutil
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
from zipfile import ZipFile

from project_runtime import file_sha256, project_path, write_csv, write_json

CLASS_NAMES = ("prohibitory", "danger", "mandatory", "other")
CLASS_GROUPS = (
    {0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 15, 16},
    {11, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31},
    set(range(33, 41)),
)
CLASS_MAP = {original: group for group, ids in enumerate(CLASS_GROUPS) for original in ids}
FRAME = re.compile(r"[0-9]{5}\.ppm")


def download(config):
    options = config["data"]
    destination = project_path(options["archive"])
    if destination.is_file():
        with ZipFile(destination) as archive:
            release_members(archive)
        verify_hash(destination, options)
        print(f"Using existing GTSDB archive {destination}")
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(".zip.part")
    offset = partial.stat().st_size if partial.exists() else 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    request = Request(options["url"], headers=headers)
    print(f"Downloading GTSDB to {destination}", flush=True)
    with urlopen(request, timeout=60) as response:
        resume = response.status == 206 and offset > 0
        if resume and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
            raise ValueError("The download server returned an unexpected byte range.")
        with partial.open("ab" if resume else "wb") as stream:
            shutil.copyfileobj(response, stream, length=1024 * 1024)
    with ZipFile(partial) as archive:
        release_members(archive)
    verify_hash(partial, options)
    partial.replace(destination)


def verify_hash(path, options):
    digest = file_sha256(path)
    if options.get("sha256") and digest != options["sha256"]:
        raise ValueError(f"GTSDB checksum mismatch for {path}. Replace the file with the official archive.")
    return digest


def release_members(archive):
    directories = {}
    for info in archive.infolist():
        path = PurePosixPath(info.filename)
        if FRAME.fullmatch(path.name) or path.name == "gt.txt":
            directory = directories.setdefault(path.parent, {})
            if path.name in directory:
                raise ValueError(f"Duplicate archive member {info.filename}")
            directory[path.name] = info
    expected = {f"{index:05}.ppm" for index in range(900)} | {"gt.txt"}
    matches = [directory for directory in directories.values() if directory.keys() == expected]
    if len(matches) != 1:
        raise ValueError("Expected the official full GTSDB archive with 900 numbered scenes and gt.txt.")
    return matches[0]


def split_frames(split_seed, validation_images):
    if not 0 < validation_images < 600:
        raise ValueError("validation_images must be between 1 and 599.")
    dev_ids = list(range(600))
    random.Random(split_seed).shuffle(dev_ids)
    return {
        "train": sorted(dev_ids[validation_images:]),
        "val": sorted(dev_ids[:validation_images]),
        "test": list(range(600, 900)),
    }


def read_annotations(text, frame_names):
    annotations = {name: [] for name in frame_names}
    for line_number, row in enumerate(csv.reader(text.splitlines(), delimiter=";"), 1):
        if not row:
            continue
        try:
            name, *values = row
            bounds = tuple(map(int, values))
            x1, y1, x2, y2, original = bounds
            if name not in annotations or not 0 <= original <= 42:
                raise ValueError("unknown frame or class")
        except ValueError as exc:
            raise ValueError(f"Invalid GTSDB annotation at line {line_number}") from exc
        annotations[name].append((x1, y1, x2, y2, CLASS_MAP.get(original, 3)))
    return annotations


def normalized_box(box, width, height):
    x1, y1, x2, y2, class_id = box
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError(f"Invalid box {box} for image {width}x{height}")
    return class_id, (x1 + x2) / (2 * width), (y1 + y2) / (2 * height), (x2 - x1) / width, (y2 - y1) / height


def write_dataset_yaml(path, root, test="images/test", names=CLASS_NAMES):
    # JSON is valid YAML and quotes paths safely on Windows.
    write_json(path, {
        "path": root.as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": test,
        "names": list(names),
    })


def prepare(config):
    options = config["data"]
    source = project_path(options["archive"])
    root = project_path(options["prepared"])
    if not source.is_file():
        raise FileNotFoundError(f"Run the download stage first. Expected {source}")
    provenance = {
        "archive_sha256": verify_hash(source, options),
        "split_seed": options["split_seed"],
        "validation_images": options["validation_images"],
    }
    root.mkdir(parents=True, exist_ok=True)
    metadata = root / "dataset.json"
    if metadata.exists():
        previous = json.loads(metadata.read_text(encoding="utf-8"))
        if any(previous[key] != value for key, value in provenance.items()):
            raise ValueError(f"Dataset settings changed. Choose a different prepared directory than {root}.")
        for split, frames in split_frames(provenance["split_seed"], provenance["validation_images"]).items():
            if any(not (root / "images" / split / f"{index:05}.png").is_file()
                   or not (root / "labels" / split / f"{index:05}.txt").is_file() for index in frames):
                raise FileNotFoundError(f"Incomplete prepared {split} split in {root}. Choose a clean prepared directory.")
        write_dataset_yaml(root / "data.yaml", root)
        print(f"Using prepared GTSDB at {root}")
        return

    from PIL import Image

    splits = split_frames(provenance["split_seed"], provenance["validation_images"])
    manifest = []
    counts = {}
    with ZipFile(source) as archive, TemporaryDirectory(dir=root) as temp:
        stage = Path(temp)
        members = release_members(archive)
        annotations = read_annotations(archive.read(members["gt.txt"]).decode("utf-8-sig"), sorted(members.keys() - {"gt.txt"}))
        for split, frames in splits.items():
            image_dir = stage / "images" / split
            label_dir = stage / "labels" / split
            image_dir.mkdir(parents=True)
            label_dir.mkdir(parents=True)
            counts[split] = {name: 0 for name in CLASS_NAMES}
            for index in frames:
                stem = f"{index:05}"
                source_name = f"{stem}.ppm"
                boxes = annotations[source_name]
                with archive.open(members[source_name]) as ppm, Image.open(ppm) as image:
                    if image.size != (1360, 800):
                        raise ValueError(f"Unexpected dimensions for {source_name}: {image.size}")
                    normalized = [normalized_box(box, *image.size) for box in boxes]
                    image.convert("RGB").save(image_dir / f"{stem}.png", compress_level=1)
                text = "".join(f"{c} {x:.9f} {y:.9f} {w:.9f} {h:.9f}\n" for c, x, y, w, h in normalized)
                (label_dir / f"{stem}.txt").write_text(text, encoding="utf-8")
                for box in boxes:
                    counts[split][CLASS_NAMES[box[-1]]] += 1
                manifest.append({"frame": source_name, "split": split, "signs": len(boxes)})
        if any(not sum(count.values()) for count in counts.values()):
            raise ValueError("At least one split has no annotations.")
        write_csv(stage / "split_manifest.csv", manifest)
        write_dataset_yaml(stage / "data.yaml", root)
        for name in ("images", "labels", "split_manifest.csv", "data.yaml"):
            if (root / name).exists():
                raise FileExistsError(f"Output already exists: {root / name}. Choose a clean prepared directory.")
        for name in ("images", "labels", "split_manifest.csv", "data.yaml"):
            (stage / name).rename(root / name)
    write_json(metadata, {**provenance, "images": {key: len(value) for key, value in splits.items()}, "signs": counts})
    print(f"Prepared {len(manifest)} scenes and labels at {root}")
