"""Verify the local CUDA runtime and pretrained checkpoints on a synthetic image."""

from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = Path(os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))).expanduser()
(CONFIG_DIR / "Ultralytics").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")


def main() -> None:
    import albumentations as A
    import cv2
    import numpy as np
    import torch
    import torchvision
    import ultralytics
    from ultralytics import YOLO

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this PyTorch environment.")

    print(f"PyTorch {torch.__version__}, torchvision {torchvision.__version__}")
    print(f"CUDA {torch.version.cuda}, GPU {torch.cuda.get_device_name(0)}")
    print(f"Ultralytics {ultralytics.__version__}, Albumentations {A.__version__}, OpenCV {cv2.__version__}")
    image = cv2.cvtColor(np.zeros((640, 640), dtype=np.uint8), cv2.COLOR_GRAY2BGR)
    image = A.GaussianBlur(p=1.0)(image=image)["image"]

    for filename in ("yolov8n.pt", "yolo11n.pt"):
        checkpoint = ROOT / "weights" / filename
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Run scripts/download_weights.ps1 to fetch {checkpoint.name}.")

        model = YOLO(str(checkpoint), task="detect")
        result, = model.predict(image, device=0, imgsz=640, verbose=False, save=False)
        if result.boxes is None or result.orig_shape != image.shape[:2]:
            raise RuntimeError(f"Unexpected detection output from {checkpoint.name}.")

        print(f"{filename}: CUDA inference passed")


if __name__ == "__main__":
    main()
