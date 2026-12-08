"""Restore training from a Pause checkpoint or the last Ultralytics checkpoint."""

import csv
import io
import os
import time

import torch
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils.torch_utils import unwrap_model

from .recovery import atomic_write, pause_request, paused_checkpoint, read_json


class TrainingPaused(Exception):
    """Return control to the pipeline without finalizing the seed."""


def load_resume_state(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("optimizer") is None or checkpoint.get("epoch", -1) < 0:
        raise ValueError(f"{path} has no resumable optimizer and epoch state.")
    saved_epoch = checkpoint["epoch"] + 1
    if saved_epoch >= checkpoint["train_args"]["epochs"]:
        raise ValueError(f"{path} already reached the configured epoch limit.")
    if "studio" in checkpoint:
        state = checkpoint["studio"]
        del state["model"]  # The trainer reloads the tensors when it initializes.
    else:
        results = checkpoint["train_results"]
        if results.get("epoch") != list(range(1, saved_epoch + 1)):
            raise ValueError(f"{path} does not contain a complete history through epoch {saved_epoch}.")
        # A crash can leave results.csv ahead of the last complete checkpoint.
        csv_text = io.StringIO()
        writer = csv.writer(csv_text, lineterminator=os.linesep)
        writer.writerow(results)
        writer.writerows([f"{value:.6g}" for value in row] for row in zip(*results.values(), strict=True))
        state = {
            "arguments": checkpoint["train_args"],
            "elapsed": results["time"][-1],
            "results": csv_text.getvalue().encode("utf-8"),
        }
    state["path"] = path
    return state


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
        state = checkpoint.get("studio")
        if state:
            unwrap_model(self.model).load_state_dict(state["model"])
            vars(self.stopper).update(state["stopper"])
        else:
            results = checkpoint["train_results"]
            epochs = results["epoch"]
            scores = results["metrics/mAP50-95(B)"]
            self.stopper.best_epoch = max(zip(epochs, scores), key=lambda item: item[1])[0]
            self.stopper.best_fitness = checkpoint["best_fitness"]
            self.stopper.possible_stop = self.start_epoch - self.stopper.best_epoch >= self.stopper.patience - 1
