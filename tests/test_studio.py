from copy import deepcopy
from errno import EADDRINUSE
from http import HTTPStatus
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

from project_runtime import DEFAULT_CONFIG, load_config
from studio import Studio, add_time_estimates, live_progress, read_history, serve
from training import run_dir
from training.recovery import atomic_json, pause_request, paused_checkpoint


class StudioTests(unittest.TestCase):
    def test_unavailable_port_falls_back_only_for_default_launch(self):
        blocked = PermissionError("Port reserved")
        blocked.winerror = 10013
        config = load_config(DEFAULT_CONFIG)
        for error in (blocked, OSError(EADDRINUSE, "Port occupied")):
            with self.subTest(error=error):
                with patch("studio.server.StudioHTTPServer") as bind, patch("builtins.print") as output:
                    server = bind.return_value
                    server.__enter__.return_value = server
                    server.server_port = 49152
                    bind.side_effect = [error, server]

                    serve(DEFAULT_CONFIG, config)

                    self.assertEqual([entry.args[0][1] for entry in bind.call_args_list], [8769, 0])
                    output.assert_called_with("Training Studio is running at http://127.0.0.1:49152", flush=True)
                    server.serve_forever.assert_called_once()

                with patch("studio.server.StudioHTTPServer", side_effect=error) as bind:
                    with self.assertRaisesRegex(SystemExit, "--port 0"):
                        serve(DEFAULT_CONFIG, config, port=8769)
                    bind.assert_called_once()

    def test_browser_opens_the_port_assigned_to_studio(self):
        config = load_config(DEFAULT_CONFIG)
        with patch("studio.server.StudioHTTPServer") as bind, patch("studio.server.Thread") as thread:
            server = bind.return_value
            server.server_port = 49152
            bind.side_effect = [OSError(EADDRINUSE, "Port occupied"), server]

            serve(DEFAULT_CONFIG, config, open_browser=True)

            self.assertEqual(thread.call_args.kwargs["args"], ("http://127.0.0.1:49152",))
            thread.return_value.start.assert_called_once()

    def test_eta_uses_batch_rate_and_tracks_remaining_seeds_in_the_experiment(self):
        def run(experiment, state, history, **extra):
            return dict(experiment=experiment, state=state, history=history, epochs=5, **extra)

        history = [{"epoch": 1, "seconds": 30}, {"epoch": 2, "seconds": 70}]
        complete = run("E1", "complete", history)
        active = run("E1", "active", history, progress={"epoch": 3, "batch": 15, "batches": 60, "batches_per_second": 2})
        pending = run("E1", "pending", [])
        other = run("E2", "pending", [])
        add_time_estimates([complete, active, pending, other])

        timing = active["timing"]
        self.assertEqual(timing["batch_seconds"], 0.5)
        self.assertEqual(timing["batches_left"], 22.5)
        self.assertEqual(timing["epoch_left"], 32.5)
        self.assertEqual(timing["seed_left"], 112.5)
        self.assertEqual(timing["experiment_left"], 312.5)
        self.assertEqual(complete["timing"]["seed_left"], 0)
        self.assertIsNone(other["timing"]["experiment_left"])

    def test_eta_uses_throughput_before_first_epoch_and_ignores_stale_batch_progress(self):
        active = dict(experiment="E1", state="active", history=[], epochs=4,
                      progress={"epoch": 1, "batch": 20, "batches": 100, "batches_per_second": 10})
        add_time_estimates([active])
        self.assertEqual(active["timing"]["seed_left"], 38)
        active["history"] = [{"epoch": 1, "seconds": 14}]
        add_time_estimates([active])
        self.assertIsNone(active["timing"]["epoch_left"])
        self.assertEqual(active["timing"]["seed_left"], 42)

    def test_reads_complete_epoch_and_ignores_partial_csv_row(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            path.write_text(
                "epoch,time,train/box_loss,train/cls_loss,train/dfl_loss,"
                "val/box_loss,val/cls_loss,val/dfl_loss,metrics/mAP50(B),metrics/mAP50-95(B)\n"
                "1,40,1,2,3,4,5,6,0.75,0.5\n"
                "2,80,1,2,",
                encoding="utf-8",
            )
            (epoch,) = read_history(path)
            self.assertEqual(epoch["training_loss"], 6)
            self.assertEqual(epoch["validation_loss"], 15)
            self.assertEqual(epoch["map50_95"], 0.5)

    def test_does_not_reuse_progress_from_the_previous_run(self):
        line = "12/200 2.26G 1 2 3 4 1280: 50% ━━━ 120/240 7.5it/s"
        self.assertEqual(live_progress([line])["batch"], 120)
        self.assertIsNone(live_progress([line, "Starting training for 200 epochs..."]))

    def test_launches_selected_run_once(self):
        with TemporaryDirectory() as directory, patch("studio.server.find_training_workers", return_value=[]), patch(
            "studio.server.subprocess.Popen"
        ) as launch:
            root = Path(directory)
            (root / "dataset.json").write_text('{"images": {"train": 480}}', encoding="utf-8")
            config = deepcopy(load_config(DEFAULT_CONFIG))
            config["data"]["prepared"] = root
            config["training"]["output"] = root / "runs"
            config_path = root / "custom.toml"
            studio = Studio(config_path, config)
            launch.return_value.poll.return_value = None
            self.assertEqual(studio.start("E1-42")[0], HTTPStatus.ACCEPTED)
            command = launch.call_args.args[0]
            self.assertEqual(command[4:7], ["--config", str(config_path.resolve()), "train"])
            self.assertEqual(command[-2:], ["--experiment", "E1"])
            self.assertEqual(studio.start("E1-123")[0], HTTPStatus.CONFLICT)
            launch.assert_called_once()

    def test_another_config_blocks_launch_and_cannot_be_paused(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = deepcopy(load_config(DEFAULT_CONFIG))
            config["data"]["prepared"] = root
            config["training"]["output"] = root / "runs"
            studio = Studio(root / "custom.toml", config)
            worker = Mock()
            with patch("studio.server.find_training_workers", return_value=[(worker, DEFAULT_CONFIG, False)]):
                self.assertEqual(studio.start("E1-42")[0], HTTPStatus.CONFLICT)
                self.assertEqual(studio.set_paused("some-other-job", True)[0], HTTPStatus.CONFLICT)
                worker.suspend.assert_not_called()

    def test_pause_requests_checkpoint_and_new_studio_resumes_saved_seed(self):
        with TemporaryDirectory() as directory, patch("studio.server.subprocess.Popen") as launch:
            root = Path(directory)
            config = load_config(DEFAULT_CONFIG)
            config["data"]["prepared"] = root
            config["training"]["output"] = root / "runs"
            config_path = (root / "custom.toml").resolve()
            run = run_dir(config, "E1", 42)
            paused_checkpoint(run).parent.mkdir(parents=True)
            worker = Mock(pid=1234)
            worker.status.return_value = "running"
            worker.create_time.return_value = 50.0
            worker.cmdline.return_value = ["python", "-m", "traffic_signs", "train", "--experiment=E1"]
            atomic_json(run / "worker.json", "1234:50.0")

            studio = Studio(config_path, config)
            with patch("studio.server.find_training_workers", return_value=[(worker, config_path, False)]):
                self.assertEqual(studio.set_paused("1234:50.0", True)[0], HTTPStatus.ACCEPTED)
                self.assertTrue(studio.snapshot(include_details=False)["job"]["pausing"])
                self.assertEqual(pause_request(run).read_text(encoding="utf-8"), '"1234:50.0"')
                worker.suspend.assert_not_called()

            paused_checkpoint(run).touch()
            with patch("studio.server.find_training_workers", return_value=[]):
                restarted = Studio(config_path, config)
                status = restarted.snapshot(include_details=False)
                self.assertFalse(status["busy"])
                self.assertEqual(status["active"], "E1-42")
                self.assertTrue(status["job"]["checkpoint"])
                self.assertEqual(restarted.set_paused(status["job"]["id"], False)[0], HTTPStatus.ACCEPTED)
                self.assertEqual(launch.call_args.args[0][-4:], ["--experiment", "E1", "--resume", "42"])
                launch.return_value.poll.return_value = None
                self.assertEqual(restarted.set_paused(status["job"]["id"], False)[0], HTTPStatus.CONFLICT)
                launch.assert_called_once()

    def test_resume_recovers_owned_interrupted_seed_from_regular_checkpoint(self):
        with TemporaryDirectory() as directory, patch("studio.server.find_training_workers", return_value=[]), patch(
            "studio.server.subprocess.Popen"
        ) as launch:
            root = Path(directory)
            config = load_config(DEFAULT_CONFIG)
            config["training"]["output"] = root
            run = run_dir(config, "E4", 123)
            weights = run / "weights"
            weights.mkdir(parents=True)
            (weights / "last.pt").write_bytes(b"partial checkpoint")
            studio = Studio(root / "custom.toml", config)
            self.assertIsNone(studio.snapshot(include_details=False)["job"])

            for name in ("last.pt", "best.pt"):
                with ZipFile(weights / name, "w") as archive:
                    archive.writestr("checkpoint/data.pkl", b"fixture")
            status = studio.snapshot(include_details=False)
            self.assertEqual(status["active"], "E4-123")
            self.assertFalse(status["busy"])
            self.assertTrue(status["job"]["interrupted"])
            self.assertEqual(studio.set_paused(status["job"]["id"], False)[0], HTTPStatus.ACCEPTED)
            self.assertEqual(launch.call_args.args[0][-4:], ["--experiment", "E4", "--resume", "123"])

    def test_studio_lists_archived_runs_from_their_own_output(self):
        with TemporaryDirectory() as directory, patch("studio.server.find_training_workers", return_value=[]):
            root = Path(directory)
            (root / "dataset.json").write_text('{"images": {"train": 480}}', encoding="utf-8")
            original = load_config(DEFAULT_CONFIG)
            original["training"]["output"] = root / "original"
            run = run_dir(original, "E1", 42)
            (run / "weights").mkdir(parents=True)
            (run / "weights/best.pt").touch()
            (run / "run.json").write_text('{"settings": {}}', encoding="utf-8")
            old_pause = paused_checkpoint(run_dir(original, "E2", 42))
            old_pause.parent.mkdir(parents=True)
            old_pause.touch()

            config_path = DEFAULT_CONFIG.with_name("experiments-revised-final.toml")
            revised = load_config(config_path)
            revised["studio"]["history"] = revised["studio"]["history"][:1]
            revised["data"]["prepared"] = root
            revised["training"]["output"] = root / "revised"
            with patch("studio.server.load_config", return_value=original):
                studio = Studio(config_path, revised)

            status = studio.snapshot(include_details=False)
            runs = {row["id"]: row for row in status["runs"]}
            self.assertEqual(len(runs), 21)
            self.assertEqual(runs["E1-42"]["state"], "complete")
            self.assertEqual(runs["E2-42"]["state"], "incomplete")
            for name in ("E3", "E4", "E5"):
                self.assertTrue(runs[f"{name}-42"]["reference"])
                self.assertEqual(runs[f"{name}-42"]["epochs"], 200)
            self.assertFalse(runs["E4-revised-42"]["reference"])
            self.assertEqual(runs["E4-revised-42"]["epochs"], 200)
            self.assertIsNone(status["job"])
            self.assertIsNone(status["start_block"])
            self.assertEqual(studio.start("E2-42")[0], HTTPStatus.CONFLICT)

    def test_published_bundle_is_visible_without_creating_a_local_run(self):
        with TemporaryDirectory() as directory, patch("studio.server.find_training_workers", return_value=[]):
            root = Path(directory)
            (root / "dataset.json").write_text('{"images": {"train": 480}}', encoding="utf-8")
            path = DEFAULT_CONFIG.with_name("experiments-revised-final.toml")
            config = load_config(path)
            bundle = root / "archive"
            entry = next(item for item in config["studio"]["history"] if item.get("bundle") == "docs/results/e5-revised")
            config["studio"]["history"] = [{**entry, "bundle": bundle}]
            config["data"]["prepared"] = root
            config["training"]["output"] = root / "local"

            history = bundle / "training/seed-42/results.csv"
            history.parent.mkdir(parents=True)
            history.write_text(
                "epoch,time,train/box_loss,train/cls_loss,train/dfl_loss,"
                "val/box_loss,val/cls_loss,val/dfl_loss,metrics/mAP50(B),metrics/mAP50-95(B)\n"
                "1,10,1,1,1,1,1,1,0.5,0.4\n",
                encoding="utf-8",
            )
            metric = bundle / "metrics/seed-42.json"
            metric.parent.mkdir()
            metric.write_text('{"benchmark": {"hardware": "RTX 5070"}}', encoding="utf-8")

            studio = Studio(path, config)
            with patch.object(studio, "gpu_status", return_value=None):
                status = studio.snapshot()
            runs = {run["id"]: run for run in status["runs"]}
            archived = runs["E5-revised (RTX 5070)-42"]
            self.assertTrue(archived["reference"])
            self.assertEqual(archived["state"], "complete")
            self.assertEqual(archived["history"][0]["epoch"], 1)
            self.assertEqual(archived["benchmark"]["benchmark"]["hardware"], "RTX 5070")
            self.assertEqual(runs["E5-revised-42"]["state"], "pending")
            self.assertIsNone(status["start_block"])
            self.assertEqual(studio.start(archived["id"])[0], HTTPStatus.CONFLICT)

    def test_studio_can_stop_its_run_between_checkpoint_writes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            original = load_config(DEFAULT_CONFIG)
            original["training"]["output"] = root / "original"
            weights = run_dir(original, "E4", 42) / "weights"
            weights.mkdir(parents=True)
            checkpoint = weights / "last.pt"
            checkpoint.write_bytes(b"partial checkpoint")
            worker = Mock(pid=2345)
            worker.is_running.return_value = True
            worker.create_time.return_value = 678.0
            worker.status.return_value = "running"
            worker.cmdline.return_value = ["python", "-m", "traffic_signs", "train", "--experiment=E4"]
            studio = Studio(DEFAULT_CONFIG, original)
            with patch("studio.server.find_training_workers", return_value=[(worker, DEFAULT_CONFIG, False)]):
                status = studio.snapshot(include_details=False)
                self.assertEqual(status["active"], "E4-42")
                self.assertEqual(studio.stop("stale-job")[0], HTTPStatus.CONFLICT)
                worker.suspend.assert_not_called()

                job_id = status["job"]["id"]
                self.assertEqual(studio.stop(job_id)[0], HTTPStatus.CONFLICT)
                worker.resume.assert_called_once()
                worker.kill.assert_not_called()

                with ZipFile(checkpoint, "w") as archive:
                    archive.writestr("checkpoint/data.pkl", b"fixture")
                self.assertEqual(studio.stop(job_id)[0], HTTPStatus.ACCEPTED)
                worker.kill.assert_called_once()
                worker.resume.assert_called_once()
                self.assertTrue(checkpoint.is_file())

    def test_archived_worker_blocks_a_launch_without_exposing_training_controls(self):
        pilot_path = DEFAULT_CONFIG.with_name("experiments-revised.toml")
        final_path = DEFAULT_CONFIG.with_name("experiments-revised-final.toml")
        configs = {path: load_config(path) for path in (DEFAULT_CONFIG, pilot_path, final_path)}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for path, config in configs.items():
                config["training"]["output"] = root / path.stem
            pilot = configs[pilot_path]
            run_dir(pilot, "E4-revised", 42).mkdir(parents=True)
            worker = Mock(pid=4321)
            worker.create_time.return_value = 678.0
            worker.status.return_value = "running"
            worker.cmdline.return_value = ["python", "-m", "traffic_signs", "train", "--experiment", "E4-revised"]
            with patch("studio.server.load_config", side_effect=configs.__getitem__):
                studio = Studio(final_path, configs[final_path])
            with patch("studio.server.find_training_workers", return_value=[(worker, pilot_path, False)]), patch.object(
                studio, "gpu_status", return_value=None
            ):
                status = studio.snapshot()
                runs = {row["id"]: row for row in status["runs"]}
                archived = runs["E4-revised (pilot)-42"]
                self.assertTrue(archived["reference"])
                self.assertEqual(archived["epochs"], 60)
                self.assertEqual(runs["E4-revised-42"]["state"], "pending")
                self.assertEqual(runs["E4-revised-42"]["epochs"], 200)
                self.assertIsNone(status["active"])
                self.assertIsNone(status["job"])
                self.assertTrue(status["busy"])
                self.assertEqual(studio.start("E4-revised-42")[0], HTTPStatus.CONFLICT)
                self.assertEqual(studio.stop("4321:678.0")[0], HTTPStatus.CONFLICT)
                worker.kill.assert_not_called()
