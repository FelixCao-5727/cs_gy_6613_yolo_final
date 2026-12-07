from copy import deepcopy
from http import HTTPStatus
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from traffic_signs.common import DEFAULT_CONFIG, load_config
from traffic_signs.studio import Studio, add_time_estimates, live_progress, read_history
from traffic_signs.training import run_dir


class StudioTests(unittest.TestCase):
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
        with TemporaryDirectory() as directory, patch("traffic_signs.studio.find_training_workers", return_value=[]), patch(
            "traffic_signs.studio.subprocess.Popen"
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
            with patch("traffic_signs.studio.find_training_workers", return_value=[(worker, DEFAULT_CONFIG, False)]):
                self.assertEqual(studio.start("E1-42")[0], HTTPStatus.CONFLICT)
                self.assertEqual(studio.set_paused("some-other-job", True)[0], HTTPStatus.CONFLICT)
                worker.suspend.assert_not_called()

    def test_revised_studio_lists_original_runs_from_their_own_output(self):
        with TemporaryDirectory() as directory, patch("traffic_signs.studio.find_training_workers", return_value=[]):
            root = Path(directory)
            (root / "dataset.json").write_text('{"images": {"train": 480}}', encoding="utf-8")
            original = load_config(DEFAULT_CONFIG)
            original["training"]["output"] = root / "original"
            run = run_dir(original, "E1", 42)
            (run / "weights").mkdir(parents=True)
            (run / "weights/best.pt").touch()
            (run / "run.json").write_text('{"settings": {}}', encoding="utf-8")
            run_dir(original, "E2", 42).mkdir(parents=True)

            config_path = DEFAULT_CONFIG.with_name("experiments-revised.toml")
            revised = load_config(config_path)
            revised["data"]["prepared"] = root
            revised["training"]["output"] = root / "revised"
            with patch("traffic_signs.studio.load_config", return_value=original):
                studio = Studio(config_path, revised)

            status = studio.snapshot(include_details=False)
            runs = {row["id"]: row for row in status["runs"]}
            self.assertEqual(len(runs), 24)
            self.assertEqual(runs["E1-42"]["state"], "complete")
            self.assertEqual(runs["E2-42"]["state"], "incomplete")
            for name in ("E3", "E4", "E5"):
                self.assertTrue(runs[f"{name}-42"]["reference"])
                self.assertEqual(runs[f"{name}-42"]["epochs"], 200)
            self.assertFalse(runs["E4-revised-42"]["reference"])
            self.assertEqual(runs["E4-revised-42"]["epochs"], 60)
            self.assertIsNone(status["start_block"])
            self.assertEqual(studio.start("E2-42")[0], HTTPStatus.CONFLICT)
