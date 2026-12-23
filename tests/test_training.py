"""Exercise only path guards. No patient files or models are needed."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from train.paths import crown_file, new_run, source_root


class TrainingPathsTest(unittest.TestCase):
    def setUp(self):
        patcher = patch.dict(os.environ, HD_DENTAL_RUNS="")
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_external_run_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            runs = root / "outside"
            os.environ["HD_DENTAL_RUNS"] = str(runs)
            self.assertEqual(new_run(root, "prep"), runs / "prep")
            self.assertEqual(source_root(root, "runs/prep"), runs / "prep")
            self.assertFalse((root / "runs").exists())

    def test_input_and_exclusive_output_are_independent(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            (root / "retrained").mkdir()
            self.assertEqual(source_root(root, None), root)
            with patch("prior.assets.manifest", return_value={"workspace": {"repair": "retrained"}}):
                self.assertEqual(source_root(root, "retrained"), root / "retrained")
            prep = new_run(root, "prep")
            self.assertEqual(prep, root / "runs" / "prep")
            self.assertEqual(source_root(root, "runs/prep"), prep)
            with self.assertRaises(FileExistsError):
                new_run(root, "prep")
            self.assertEqual(list(prep.iterdir()), [])

    def test_unsafe_ids_and_inputs_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            for name in ("", ".", "..", "../models", "x:y", "/absolute", "con", "run."):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    new_run(root, name)
            self.assertFalse((root / "runs").exists())
            with self.assertRaises(ValueError):
                source_root(root, "runs/../models")
            with self.assertRaises(ValueError):
                crown_file(root, "../other.npz")
            with self.assertRaises(ValueError):
                crown_file(root, "models/file.npz")

    def test_redirected_output_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            (root / "models").mkdir()
            # Windows CI may not grant the privilege needed to create a symlink.
            resolve = Path.resolve

            def redirected(path, strict=False):
                if path == root / "runs":
                    return root / "models"
                return resolve(path, strict=strict)

            with patch.object(Path, "resolve", redirected), self.assertRaises(ValueError):
                new_run(root, "unexpected")
            self.assertFalse((root / "runs").exists())
            self.assertEqual(list((root / "models").iterdir()), [])

    def test_crown_path_stays_under_corpus(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            crown = root / "data" / "crowns" / "train" / "sample" / "upper_11.npz"
            crown.parent.mkdir(parents=True)
            crown.touch()
            self.assertEqual(crown_file(root, str(crown.relative_to(root))), crown)
            with self.assertRaises(ValueError):
                crown_file(root, str(crown))
