"""Serve the local training studio with real pipeline outputs."""

import csv
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from math import isfinite
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
from threading import Lock
import time
from zipfile import BadZipFile, ZipFile

import psutil

from project_runtime import DEFAULT_CONFIG, ROOT, load_config, project_path
from training import run_dir, select_runs
from training.recovery import atomic_json, pause_request, paused_checkpoint, read_json, worker_id

STUDIO_ROOT = Path(__file__).parent
STATIC_FILES = {
    "/": ("views/index.html", "text/html; charset=utf-8"),
    "/graphs": ("views/graphs.html", "text/html; charset=utf-8"),
    "/graphs.js": ("static/scripts/graphs.js", "text/javascript; charset=utf-8"),
    "/studio.css": ("static/styles/studio.css", "text/css; charset=utf-8"),
    "/studio.js": ("static/scripts/studio.js", "text/javascript; charset=utf-8"),
    "/Saira.ttf": ("static/fonts/Saira.ttf", "font/ttf"),
    "/endfield-chevrons.png": ("static/images/endfield-chevrons.png", "image/png"),
    "/endfield-header-background.png": ("static/images/endfield-header-background.png", "image/png"),
    "/endfield-title.png": ("static/images/endfield-title.png", "image/png"),
    "/topographic-background.png": ("static/images/topographic-background.png", "image/png"),
}
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
PROGRESS = re.compile(r"^\s*(\d+)/(\d+)\s+\S+G\s+.*?\s(\d+)/(\d+)\s+([\d.]+)it/s")
MAX_LOG_BYTES = 24_000
LIVE_LOG_SECONDS = 120


def read_log(path):
    try:
        with path.open("rb") as stream:
            size = stream.seek(0, 2)
            stream.seek(max(0, size - MAX_LOG_BYTES))
            text = stream.read().decode("utf-8", errors="replace")
    except OSError:
        return []
    lines = ANSI.sub("", text).splitlines()
    if size > MAX_LOG_BYTES:
        lines = lines[1:]
    return [line.strip() for line in lines if line.strip()]


def read_history(path):
    try:
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream, skipinitialspace=True))
    except OSError:
        return []

    history = []
    for row in rows:
        try:
            fields = {name.strip(): float(value) for name, value in row.items()}
            if not all(map(isfinite, fields.values())):
                continue
            history.append({
                "epoch": int(fields["epoch"]),
                "seconds": fields["time"],
                "training_loss": sum(fields[f"train/{part}_loss"] for part in ("box", "cls", "dfl")),
                "validation_loss": sum(fields[f"val/{part}_loss"] for part in ("box", "cls", "dfl")),
                "map50": fields["metrics/mAP50(B)"],
                "map50_95": fields["metrics/mAP50-95(B)"],
            })
        except (AttributeError, KeyError, TypeError, ValueError):
            # The trainer may be writing a CSV row during the poll.
            continue
    return history


def modified_at(path):
    try:
        return path.stat().st_mtime
    except OSError:
        return 0


def live_progress(lines):
    for line in reversed(lines):
        match = PROGRESS.match(line)
        if match:
            epoch, epochs, batch, batches = map(int, match.groups()[:4])
            return dict(epoch=epoch, epochs=epochs, batch=batch, batches=batches, batches_per_second=float(match[5]))
        if line.startswith(("Logging results to", "Starting training for", "Validating ")):
            break
    return None


def epoch_pace(history):
    recent = history[-8:]
    intervals = [
        right["seconds"] - left["seconds"]
        for left, right in zip(recent, recent[1:])
        if right["epoch"] == left["epoch"] + 1 and right["seconds"] > left["seconds"]
    ]
    if intervals:
        return median(intervals)
    if recent and recent[-1]["epoch"] > 0 and recent[-1]["seconds"] > 0:
        return recent[-1]["seconds"] / recent[-1]["epoch"]
    return None


def add_time_estimates(runs):
    pace_by_experiment = {}
    first_epoch_pace = {}
    for run in runs:
        history = run["history"]
        pace = epoch_pace(history)
        if pace is not None:
            pace_by_experiment.setdefault(run["experiment"], []).append(pace)
        progress = run.get("progress")
        if progress and progress["batch"] >= 5 and progress["batches_per_second"] > 0:
            first_epoch_pace[run["experiment"]] = progress["batches"] / progress["batches_per_second"]

    experiment_totals = {}
    for run in runs:
        history = run["history"]
        completed = history[-1]["epoch"] if history else 0
        remaining_epochs = max(0, run["epochs"] - completed)
        peers = pace_by_experiment.get(run["experiment"])
        pace = epoch_pace(history) or (median(peers) if peers else first_epoch_pace.get(run["experiment"]))
        seed_left = 0 if run["state"] == "complete" else remaining_epochs * pace if pace is not None else None
        timing = {"batch_seconds": None, "batches_left": None, "epoch_left": None, "seed_left": seed_left}

        progress = run.get("progress")
        if progress and progress["epoch"] == completed + 1 and progress["batch"] >= 5:
            rate = progress["batches_per_second"]
            if rate > 0:
                batch_seconds = 1 / rate
                batches_left = max(0, progress["batches"] - progress["batch"]) * batch_seconds
                epoch_train_seconds = progress["batches"] * batch_seconds
                # The completed epoch durations also include validation and checkpoint writes.
                overhead = max(0, pace - epoch_train_seconds) if pace is not None else 0
                epoch_left = batches_left + overhead
                timing.update(batch_seconds=batch_seconds, batches_left=batches_left, epoch_left=epoch_left)
                if pace is not None:
                    timing["seed_left"] = epoch_left + max(0, remaining_epochs - 1) * pace
        run["timing"] = timing
        experiment_totals.setdefault(run["experiment"], []).append(timing["seed_left"])

    for run in runs:
        values = experiment_totals[run["experiment"]]
        run["timing"]["experiment_left"] = sum(values) if None not in values else None


def find_training_workers():
    matches = []
    for process in psutil.process_iter(["name"]):
        if process.info["name"] not in {"python.exe", "python", "python3", "python3.12"}:
            continue
        try:
            arguments = process.cmdline()
            command = arguments[arguments.index("-m") + 1:]
            if not command or command[0] != "traffic_signs" or Path(process.cwd()) != ROOT:
                continue
            config_path = DEFAULT_CONFIG
            stage = command[1:]
            if len(stage) >= 2 and stage[0] == "--config":
                config_path = project_path(stage[1])
                stage = stage[2:]
            elif stage and stage[0].startswith("--config="):
                config_path = project_path(stage[0].split("=", 1)[1])
                stage = stage[1:]
            if stage and stage[0] == "train":
                matches.append((process, process.ppid(), config_path, "--smoke" in stage))
        except (psutil.Error, OSError, ValueError):
            continue

    # On Windows a venv can launch a second Python process with the same arguments.
    parent_ids = {parent for _, parent, _, _ in matches}
    return [(process, config_path, smoke) for process, _, config_path, smoke in matches
            if process.pid not in parent_ids]


class Studio:
    def __init__(self, config_path, config):
        self.config_path = Path(config_path).resolve()
        self.config = config
        self.root = project_path(config["data"]["prepared"])
        self.plans = {}
        reference = config.get("studio", {})
        if reference.get("reference_experiments"):
            original_path = project_path(reference["reference_config"])
            original = load_config(original_path)
            original_runs = select_runs(original, reference["reference_experiments"], None)
            self.plans[original_path] = (original, original_runs)
        self.pilot_config_path = None
        if reference.get("pilot_config"):
            self.pilot_config_path = project_path(reference["pilot_config"])
            pilot = load_config(self.pilot_config_path)
            self.plans[self.pilot_config_path] = (pilot, select_runs(pilot, None, None))
        self.plans[self.config_path] = (config, select_runs(config, None, None))
        self.lock = Lock()
        self.process = None
        self.stopped_at = 0.0
        self.gpu = None
        self.gpu_checked = 0.0

    def experiment_label(self, config_path, name):
        return f"{name} (pilot)" if name and config_path == self.pilot_config_path else name

    def training_job(self, workers):
        if len(workers) != 1:
            return None, None
        worker, config_path, smoke = workers[0]
        if config_path not in self.plans or smoke:
            return None, None
        try:
            if not worker.is_running():
                return None, None
            arguments = worker.cmdline()
            experiment = next((
                argument.removeprefix("--experiment=") if argument.startswith("--experiment=") else value
                for argument, value in zip(arguments, [*arguments[1:], ""])
                if argument == "--experiment" or argument.startswith("--experiment=")
            ), None)
            if experiment and not any(name == experiment for name, _, _ in self.plans[config_path][1]):
                return None, None
            return worker, {
                "id": worker_id(worker),
                "paused": worker.status() == psutil.STATUS_STOPPED,
                "config": str(config_path),
                "experiment": experiment,
                "experiment_label": self.experiment_label(config_path, experiment),
                "controllable": config_path != self.pilot_config_path,
            }
        except psutil.Error:
            return None, None

    def gpu_status(self):
        now = time.monotonic()
        if now - self.gpu_checked < 5:
            return self.gpu
        self.gpu_checked = now
        device = self.config["training"]["device"]
        try:
            response = subprocess.check_output(
                ["nvidia-smi", "-i", str(device),
                 "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                 "--format=csv,noheader,nounits"],
                text=True, timeout=2, stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            name, utilization, used, total, temperature = next(csv.reader(response.splitlines(), skipinitialspace=True))
            self.gpu = dict(name=name, utilization=int(utilization), used_mib=int(used),
                            total_mib=int(total), temperature=int(temperature))
        except (OSError, subprocess.SubprocessError, StopIteration, ValueError):
            self.gpu = None
        return self.gpu

    def snapshot(self, include_details=True):
        workers = find_training_workers()
        _, job = self.training_job(workers)
        active_config = Path(job["config"]) if job else self.config_path
        active_output = project_path(self.plans[active_config][0]["training"]["output"])
        logs = [active_output / "full-training.log", active_output / "studio-training.log"]
        log_path = max(logs, key=modified_at)
        log_time = modified_at(log_path)
        managed = self.process is not None and self.process.poll() is None
        recent = log_time > self.stopped_at and time.time() - log_time < LIVE_LOG_SECONDS
        busy = bool(workers or managed or recent)
        dataset = read_json(self.root / "dataset.json")
        runs = []
        unfinished = []
        active_candidates = []
        pause_candidates = []
        for config_path, (config, plan) in self.plans.items():
            reference = config_path != self.config_path
            pilot = config_path == self.pilot_config_path
            training = config["training"]
            output = project_path(training["output"])
            for name, seed, spec in plan:
                directory = run_dir(config, name, seed)
                history_path = directory / "results.csv"
                record = read_json(directory / "run.json")
                complete = bool(record) and (directory / "weights" / "best.pt").is_file()
                state = "complete" if complete else "incomplete" if directory.is_dir() else "pending"
                label = self.experiment_label(config_path, name)
                row = dict(id=f"{label}-{seed}", experiment=label, seed=seed, model=spec["model"],
                           augmentation=spec["augmentation"], state=state, reference=reference, pilot=pilot,
                           epochs=training["epochs"], size=spec.get("imgsz", training["imgsz"]),
                           batch=training["batch"], optimizer=training["optimizer"], lr=training["lr0"])
                if state == "incomplete":
                    if not reference:
                        unfinished.append(row)
                    if config_path == active_config and (not job or job["experiment"] in {None, name}):
                        active_candidates.append((max(modified_at(directory), modified_at(history_path)), row))
                    pause_path = paused_checkpoint(directory)
                    if pause_path.is_file():
                        row["state"] = "paused"
                        pause_candidates.append((modified_at(pause_path), config_path, name, row))
                if include_details:
                    row["history"] = read_history(history_path)
                    evaluation = output / "evaluation" / name / f"seed-{seed}" / "metrics.json"
                    row["benchmark"] = read_json(evaluation)
                runs.append(row)

        active = None
        if not workers and not managed and pause_candidates:
            saved_at, config_path, name, active = max(pause_candidates, key=lambda item: item[0])
            job = {
                "id": f"checkpoint:{active['id']}:{saved_at}",
                "paused": True,
                "checkpoint": True,
                "config": str(config_path),
                "experiment": name,
                "experiment_label": active["experiment"],
                "seed": active["seed"],
                "controllable": not active["pilot"],
            }
            busy = False
            active_config = config_path
            output = project_path(self.plans[config_path][0]["training"]["output"])
            log_path = max((output / "full-training.log", output / "studio-training.log"), key=modified_at)
        elif job or managed or (recent and not workers):
            active = max(active_candidates, key=lambda item: item[0], default=(0, None))[1]
            if active is not None:
                active["state"] = "paused" if job and job["paused"] else "active"
                if job:
                    config = self.plans[active_config][0]
                    name = job["experiment"] or (
                        active["experiment"].removesuffix(" (pilot)") if active["pilot"] else active["experiment"]
                    )
                    directory = run_dir(config, name, active["seed"])
                    job["seed"] = active["seed"]
                    job["experiment"] = name
                    job["experiment_label"] = active["experiment"]
                    job["pause_available"] = read_json(directory / "worker.json") == job["id"]
                    job["pausing"] = read_json(pause_request(directory)) == job["id"]
        lines = read_log(log_path) if include_details else []
        if active is not None and not (job and job.get("checkpoint")):
            active["progress"] = live_progress(lines)
        if include_details:
            add_time_estimates(runs)

        if job and job.get("checkpoint"):
            start_block = ("Paused at a saved checkpoint. Resume to continue." if job["controllable"] else
                           "The pilot is paused. Resume it from the pilot Training Studio on port 8768.")
        elif job and active_config == self.pilot_config_path:
            start_block = "The pilot is using the GPU. Manage it from the pilot Training Studio on port 8768."
        elif job and job["paused"]:
            start_block = "Training is paused. Resume the current job to continue."
        elif workers and not job and not managed:
            start_block = "Another training job is using this repository."
        elif busy:
            start_block = "A training job is active or wrote to the log recently."
        elif unfinished:
            start_block = "An incomplete run needs checkpoint recovery before another run can launch here."
        elif not dataset:
            start_block = "Prepare the configured dataset before starting training."
        else:
            start_block = None

        return dict(dataset=dataset, runs=runs, start_block=start_block,
                    busy=busy, job=job, active=active["id"] if active else None,
                    log=lines[-70:], log_name=f"Pilot · {log_path.name}" if active_config == self.pilot_config_path else log_path.name,
                    gpu=self.gpu_status() if include_details else None)

    def start(self, run_id):
        with self.lock:
            status = self.snapshot(include_details=False)
            run = next((row for row in status["runs"] if row["id"] == run_id), None)
            if not run:
                return HTTPStatus.BAD_REQUEST, "Select a run from the configured training plan."
            if run["pilot"]:
                return HTTPStatus.CONFLICT, "Start this experiment from the pilot Training Studio on port 8768."
            if run["reference"]:
                return HTTPStatus.CONFLICT, "Start this experiment from the original Training Studio."
            if status["start_block"]:
                return HTTPStatus.CONFLICT, status["start_block"]
            if not any(row["experiment"] == run["experiment"] and row["state"] == "pending" for row in status["runs"]):
                return HTTPStatus.CONFLICT, "Select an experiment with pending seeds."
            self.launch_training(self.config_path, run["experiment"])
            return HTTPStatus.ACCEPTED, "Experiment launched. Training stops after its configured seeds finish."

    def launch_training(self, config_path, experiment, resume_seed=None):
        config = self.plans[config_path][0]
        output = project_path(config["training"]["output"])
        output.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, "-u", "-m", "traffic_signs", "--config", str(config_path), "train",
                   "--experiment", experiment]
        if resume_seed is not None:
            command.extend(["--resume", str(resume_seed)])
        with (output / "studio-training.log").open("ab") as log:
            self.process = subprocess.Popen(
                command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )

    def set_paused(self, job_id, paused):
        with self.lock:
            job = self.snapshot(include_details=False)["job"]
            if job is None or job["id"] != job_id:
                return HTTPStatus.CONFLICT, "The active training job changed. Check the current status."
            if not job["controllable"]:
                return HTTPStatus.CONFLICT, "Manage this job from the pilot Training Studio on port 8768."
            config_path = Path(job["config"])
            if job.get("checkpoint"):
                if paused:
                    return HTTPStatus.CONFLICT, "Training is already paused at a saved checkpoint."
                self.launch_training(config_path, job["experiment"], job["seed"])
                return HTTPStatus.ACCEPTED, "Continuing training from the saved checkpoint."
            if paused:
                if not job.get("pause_available") or job["paused"]:
                    return HTTPStatus.CONFLICT, "Checkpoint pause is unavailable for this running process."
                directory = run_dir(self.plans[config_path][0], job["experiment"], job["seed"])
                atomic_json(pause_request(directory), job_id)
                return HTTPStatus.ACCEPTED, "Pause requested. Wait for the checkpoint before restarting."

            worker, live_job = self.training_job(find_training_workers())
            if live_job is None or live_job["id"] != job_id or not live_job["paused"]:
                return HTTPStatus.CONFLICT, "The training job is not paused."
            try:
                worker.resume()
            except psutil.NoSuchProcess:
                return HTTPStatus.CONFLICT, "The training process exited."
            except psutil.Error:
                return HTTPStatus.FORBIDDEN, "The training process could not be controlled."
            return HTTPStatus.OK, "Training resumed."

    def stop(self, job_id):
        with self.lock:
            worker, job = self.training_job(find_training_workers())
            if job is None or job["id"] != job_id:
                return HTTPStatus.CONFLICT, "The active training job changed. Check the current status."
            if not job["controllable"]:
                return HTTPStatus.CONFLICT, "Manage this job from the pilot Training Studio on port 8768."
            stopped = False
            suspended_here = False
            try:
                if not job["paused"]:
                    worker.suspend()
                    suspended_here = True
                status = self.snapshot(include_details=False)
                if not status["job"] or status["job"]["id"] != job_id:
                    return HTTPStatus.CONFLICT, "The active training job changed. Check the current status."
                active = next((row for row in status["runs"] if row["id"] == status["active"]), None)
                if active:
                    config = self.plans[Path(job["config"])][0]
                    weights = run_dir(config, active["experiment"], active["seed"]) / "weights"
                    # Ultralytics writes checkpoints in place. Check for a partial ZIP while the worker is frozen.
                    for path in (weights / "last.pt", weights / "best.pt"):
                        if path.is_file():
                            with ZipFile(path) as checkpoint:
                                if checkpoint.testzip() is not None:
                                    raise BadZipFile
                worker.kill()
                stopped = True
                self.stopped_at = time.time()
            except (BadZipFile, OSError):
                return HTTPStatus.CONFLICT, "A checkpoint write is incomplete. Let training run briefly, then retry."
            except psutil.NoSuchProcess:
                return HTTPStatus.CONFLICT, "The training process exited."
            except psutil.Error:
                return HTTPStatus.FORBIDDEN, "The training process could not be stopped."
            finally:
                if suspended_here and not stopped:
                    try:
                        worker.resume()
                    except psutil.Error:
                        pass
            return HTTPStatus.ACCEPTED, "Stop requested. Saved checkpoints remain available."


def serve(config_path, config, port):
    studio = Studio(config_path, config)

    class Handler(BaseHTTPRequestHandler):
        def respond(self, code, body, content_type):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'; base-uri 'none'")
            try:
                self.end_headers()
                self.wfile.write(body)
            except ConnectionError:
                # Navigating between pages can cancel an in-flight status poll.
                return

        def json_response(self, code, value):
            self.respond(code, json.dumps(value).encode(), "application/json")

        def do_GET(self):
            if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}":
                self.send_error(HTTPStatus.FORBIDDEN)
                return
            if self.path == "/api/status":
                with studio.lock:
                    status = studio.snapshot()
                self.json_response(HTTPStatus.OK, status)
            elif self.path in STATIC_FILES:
                filename, content_type = STATIC_FILES[self.path]
                self.respond(HTTPStatus.OK, (STUDIO_ROOT / filename).read_bytes(), content_type)
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self):
            host = f"127.0.0.1:{self.server.server_port}"
            if self.headers.get("Host") != host or self.headers.get("Origin") != f"http://{host}":
                self.send_error(HTTPStatus.FORBIDDEN)
                return
            if self.path not in {"/api/start", "/api/pause", "/api/resume", "/api/stop"}:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 1024 or self.headers.get_content_type() != "application/json":
                    raise ValueError
                key = "run" if self.path == "/api/start" else "job"
                target = json.loads(self.rfile.read(size))[key]
                if not isinstance(target, str):
                    raise ValueError
            except (KeyError, TypeError, ValueError):
                self.json_response(HTTPStatus.BAD_REQUEST, {"message": "Invalid training request."})
                return
            try:
                if self.path == "/api/start":
                    code, message = studio.start(target)
                elif self.path == "/api/stop":
                    code, message = studio.stop(target)
                else:
                    code, message = studio.set_paused(target, self.path == "/api/pause")
            except OSError as error:
                code, message = HTTPStatus.INTERNAL_SERVER_ERROR, str(error)
            self.json_response(code, {"message": message})

        def log_message(self, format, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"Training Studio is running at http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
