from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from traffic_signs.common import DEFAULT_CONFIG, load_config
from traffic_signs.data import normalized_box, read_annotations, split_frames
from traffic_signs.evaluation import load_targets, match_predictions, threshold_metrics
from traffic_signs.training import augmentation_options, run_dir, select_runs, select_training_runs


class DatasetTests(unittest.TestCase):
    def test_official_test_is_independent_of_validation_seed(self):
        first = split_frames(42, 120)
        second = split_frames(123, 120)
        self.assertEqual(first["test"], second["test"])
        self.assertEqual(first["test"], list(range(600, 900)))
        self.assertEqual(len(first["train"]), 480)
        self.assertEqual(len(first["val"]), 120)
        self.assertFalse(set(first["train"]) & set(first["val"]))
        self.assertEqual(sorted(first["train"] + first["val"] + first["test"]), list(range(900)))

    def test_annotation_mapping_and_negative_images(self):
        data = read_annotations("00000.ppm;0;0;16;16;33\n00001.ppm;4;2;24;18;14", ["00000.ppm", "00001.ppm", "00002.ppm"])
        self.assertEqual(normalized_box(data["00000.ppm"][0], 100, 100), (2, 0.08, 0.08, 0.16, 0.16))
        self.assertEqual(data["00001.ppm"][0][-1], 3)
        self.assertEqual(data["00002.ppm"], [])


class ProtocolTests(unittest.TestCase):
    def test_training_selects_one_experiment_and_all_its_configured_seeds(self):
        config = load_config(DEFAULT_CONFIG)
        with TemporaryDirectory() as directory:
            config["training"]["output"] = directory
            self.assertEqual(
                [(name, seed) for name, seed, _ in select_training_runs(config, None, None)],
                [("E1", 42), ("E1", 123), ("E1", 2026)],
            )
            for seed in config["training"]["seeds"]:
                run = run_dir(config, "E1", seed)
                (run / "weights").mkdir(parents=True)
                (run / "weights" / "best.pt").touch()
                (run / "run.json").touch()
            self.assertEqual({name for name, _, _ in select_training_runs(config, None, None)}, {"E2"})
            with self.assertRaisesRegex(ValueError, "one experiment"):
                select_training_runs(config, ["E1", "E2"], None)

    def test_three_matched_seeds_and_optional_resolution(self):
        config = load_config(DEFAULT_CONFIG)
        runs = select_runs(config, None, None)
        self.assertEqual(len(runs), 15)
        self.assertEqual({name for name, _, _ in runs}, {"E1", "E2", "E3", "E4", "E5"})
        self.assertEqual(config["training"]["seeds"], [42, 123, 2026])
        self.assertEqual(config["training"]["imgsz"], 1280)
        self.assertEqual(config["experiments"]["E3-640"]["imgsz"], 640)

    def test_revised_runs_use_matched_budget_and_hold_out_fog(self):
        original = load_config(DEFAULT_CONFIG)
        revised = load_config(DEFAULT_CONFIG.with_name("experiments-revised.toml"))
        training = revised["training"]
        self.assertEqual(revised["data"], original["data"])
        self.assertEqual(revised["evaluation"], original["evaluation"])
        self.assertNotEqual(training["output"], original["training"]["output"])
        self.assertEqual((training["imgsz"], training["epochs"], training["patience"]), (1280, 60, 15))
        self.assertEqual(training["seeds"], original["training"]["seeds"])
        self.assertEqual(len(select_runs(revised, None, None)), 9)
        for name in ("E3", "E4", "E5"):
            expected = dict(original["experiments"][name])
            if name != "E3":
                expected["augmentation"] = "enhanced-no-fog"
            self.assertEqual(revised["experiments"][f"{name}-revised"], expected)

        with patch.dict("os.environ", {"NO_ALBUMENTATIONS_UPDATE": "1"}):
            original_geometry, original_transforms = augmentation_options("enhanced")
            revised_geometry, revised_transforms = augmentation_options("enhanced-no-fog")
        self.assertEqual(revised_geometry, original_geometry)
        self.assertEqual(type(original_transforms[-1]).__name__, "RandomFog")
        self.assertEqual(
            [repr(transform) for transform in revised_transforms],
            [repr(transform) for transform in original_transforms[:-1]],
        )

    def test_final_no_fog_runs_use_original_budget_in_separate_output(self):
        original = load_config(DEFAULT_CONFIG)
        pilot = load_config(DEFAULT_CONFIG.with_name("experiments-revised.toml"))
        final = load_config(DEFAULT_CONFIG.with_name("experiments-revised-final.toml"))
        self.assertEqual(final["data"], original["data"])
        self.assertEqual(final["evaluation"], original["evaluation"])
        self.assertEqual(final["training"], {**original["training"], "output": "runs/gtsdb-revised-final"})
        self.assertEqual(final["experiments"], {name: pilot["experiments"][name] for name in ("E4-revised", "E5-revised")})
        self.assertEqual(len(select_runs(final, None, None)), 6)

    def test_class_aware_matching_deduplicates_with_confidence_order(self):
        targets = [(0, (0, 0, 16, 16)), (1, (40, 40, 80, 80))]
        predictions = [
            (0, 0, 16, 16, 0.9, 0),
            (0, 0, 16, 16, 0.8, 0),
            (40, 40, 80, 80, 0.7, 0),
            (40, 40, 80, 80, 0.2, 1),
        ]
        matches = match_predictions(predictions, targets, 0.5, 32)
        first = threshold_metrics([matches], 0.25)
        self.assertEqual(first["true_positives"], 1)
        self.assertEqual(first["false_positives"], 2)
        self.assertEqual(first["small_sign_recall"], 1.0)
        self.assertEqual(first["recall"], 0.5)
        self.assertEqual(threshold_metrics([matches], 0.10)["recall"], 1.0)

    def test_duplicate_annotation_is_counted_once(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            labels = root / "labels" / "val"
            labels.mkdir(parents=True)
            (labels / "00340.txt").write_text("0 0.5 0.5 0.5 0.5\n" * 2, encoding="utf-8")
            self.assertEqual(load_targets(root, "val", "00340", 32, 32), [(0, (8, 8, 24, 24))])
