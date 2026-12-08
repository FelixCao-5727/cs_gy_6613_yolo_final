import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from project_runtime import write_json
from dataset_preparation.gtsdb import write_dataset_yaml


def corruption_transform(name, seed):
    import albumentations as A

    transforms = {
        "brightness": lambda: A.RandomBrightnessContrast(brightness_limit=(-0.30, -0.30), contrast_limit=0, p=1),
        "blur": lambda: A.GaussianBlur(blur_limit=(9, 9), sigma_limit=(2.0, 2.0), p=1),
        "fog": lambda: A.RandomFog(fog_coef_range=(0.30, 0.30), alpha_coef=0.10, p=1),
        "rain": lambda: A.RandomRain(slant_range=(-8, 8), drop_length=18, drop_width=1, p=1),
    }
    return A.Compose([transforms[name]()], seed=seed)


def build_corruptions(root, names, seed):
    if not names:
        return

    import numpy as np
    from PIL import Image

    frames = sorted((root / "images" / "test").glob("*.png"))
    if not frames:
        raise FileNotFoundError("No test images. Run prepare first.")
    recipe = {
        "seed": seed,
        "dataset": json.loads((root / "dataset.json").read_text(encoding="utf-8")),
    }
    for name in names:
        transform_repr = repr(corruption_transform(name, seed))
        metadata = {**recipe, "transform": transform_repr}
        digest = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()[:12]
        parent = root / "corruptions" / name
        destination = parent / digest
        yaml_path = destination / "data.yaml"
        if not destination.exists():
            print(f"Preparing {name} on {len(frames)} held-out scenes", flush=True)
            parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=parent) as temp:
                stage = Path(temp) / "dataset"
                images = stage / "images" / "test"
                labels = stage / "labels" / "test"
                images.mkdir(parents=True)
                labels.mkdir(parents=True)
                for source in frames:
                    transform = corruption_transform(name, seed + int(source.stem))
                    with Image.open(source) as image:
                        corrupted = transform(image=np.asarray(image.convert("RGB")))["image"]
                    Image.fromarray(corrupted).save(images / source.name, compress_level=1)
                    label = source.with_suffix(".txt").name
                    shutil.copyfile(root / "labels" / "test" / label, labels / label)
                write_json(stage / "corruption.json", metadata)
                stage.rename(destination)
        # Ultralytics requires train and val paths even when validating the test split.
        write_dataset_yaml(yaml_path, root, (destination / "images" / "test").as_posix())
        yield name, yaml_path
