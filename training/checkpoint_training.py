"""Save and restore a paused Ultralytics run at an epoch boundary."""

import time

import torch
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils.torch_utils import unwrap_model

from .recovery import atomic_write, pause_request, paused_checkpoint, read_json


class TrainingPaused(Exception):
    """Return control to the pipeline without finalizing the seed."""


def save_pause_checkpoint(trainer, directory, job_id, settings, seeds):
    if trainer.stop or read_json(pause_request(directory)) != job_id:
        return
    checkpoint = torch.load(trainer.last, map_location="cpu", weights_only=False)
    # Standard YOLO saves reduced-precision EMA and optimizer state. Keep the full
    # training model and optimizer for continuation from this specific epoch.
    ema = checkpoint["ema"].float()
    ema.load_state_dict(trainer.ema.ema.state_dict())
    checkpoint.update(
        optimizer=trainer.optimizer.state_dict(),
        studio={
            "settings": settings,
            "seeds": seeds,
            "model": unwrap_model(trainer.model).state_dict(),
            "stopper": vars(trainer.stopper),
            "elapsed": time.time() - trainer.train_time_start,
            "peak_cuda_mib": torch.cuda.max_memory_allocated(trainer.device) / 2**20
            if trainer.device.type == "cuda" else None,
            "results": trainer.csv.read_bytes(),
            "best": trainer.best.read_bytes(),
        },
    )
    atomic_write(paused_checkpoint(directory), lambda stream: torch.save(checkpoint, stream))
    raise TrainingPaused


class CheckpointTrainer(DetectionTrainer):
    def resume_training(self, checkpoint):
        super().resume_training(checkpoint)
        state = checkpoint["studio"]
        unwrap_model(self.model).load_state_dict(state["model"])
        vars(self.stopper).update(state["stopper"])
