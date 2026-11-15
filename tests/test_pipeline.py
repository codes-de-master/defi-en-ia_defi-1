"""Vérifications d'intégration sur des images synthétiques, sans réseau."""

import csv
import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from firelab.data import CLASSES, load_manifest, prepare, sha256


def synthetic(root, per_class=9, seed=7):
    rng = np.random.default_rng(seed)
    for label in CLASSES:
        (root / label).mkdir(parents=True)
        for i in range(per_class):
            # Motifs aléatoires indépendants : pas de prétention à simuler des feux.
            pixels = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(root / label / f"{i:02d}.png")


class DataTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.train, self.test = self.root / "train", self.root / "test"
        synthetic(self.train)
        synthetic(self.test, 2, seed=99)

    def tearDown(self):
        self.tmp.cleanup()

    def test_split_reproducible_with_group_and_test_leakage(self):
        copied = self.train / "fire" / "copied_from_test.png"
        shutil.copyfile(self.test / "fire" / "00.png", copied)
        # Deux images non semblables d'une même vidéo doivent rester ensemble.
        groups = self.root / "groups.csv"
        groups.write_text("path,group\ntrain/fire/00.png,video1\ntrain/fire/01.png,video1\n")
        a = prepare(self.train, self.test, self.root / "a.json", groups_csv=str(groups))
        b = prepare(self.train, self.test, self.root / "b.json", groups_csv=str(groups))
        self.assertEqual(a["id"], b["id"])
        self.assertIn(sha256(copied), [r["sha256"] for r in a["excluded"]])
        paths = {r["path"]: r for r in a["rows"] if r["root"] == "train"}
        self.assertEqual(paths["fire/00.png"]["split"], paths["fire/01.png"]["split"])
        sets = [{r["group"] for r in a["rows"] if r["split"] == s} for s in ["train", "val", "test"]]
        self.assertFalse(sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
        with self.assertRaises(FileExistsError):
            prepare(self.train, self.test, self.root / "a.json")
        load_manifest(self.root / "a.json")
        (self.train / "fire" / "00.png").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            load_manifest(self.root / "a.json")

    def test_conflicting_labels_rejected(self):
        shutil.copyfile(self.train / "fire" / "00.png", self.train / "no_fire" / "conflict.png")
        with self.assertRaisesRegex(ValueError, "contradictoires"):
            prepare(self.train, self.test, self.root / "manifest.json")


class IntegrationTests(unittest.TestCase):
    def test_vlm_token_budget_checked_before_loading(self):
        from firelab.media import describe
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result"
            for budget in [0, 4097]:
                with self.assertRaisesRegex(ValueError, "max_new_tokens"):
                    describe("missing.mp4", output, max_new_tokens=budget)
            self.assertFalse(output.exists())

    @unittest.skipUnless(importlib.util.find_spec("qwen_vl_utils"), "Installer l'option [vlm] pour ce test")
    def test_vlm_preprocessing_preserves_video_timestamps(self):
        import cv2
        from firelab.media import prepare_vlm_video
        with tempfile.TemporaryDirectory() as directory:
            clip = Path(directory) / "clip.mp4"
            writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 4, (128, 128))
            for i in range(8):
                writer.write(np.full((128, 128, 3), i * 20, dtype=np.uint8))
            writer.release()
            prepared = prepare_vlm_video(clip)
            self.assertEqual(prepared["metadata"][0]["frames_indices"], [0, 7])
            self.assertEqual(prepared["metadata"][0]["fps"], 4)
            self.assertEqual(prepared["sampling"]["timestamps_s"], [0, 1.75])
            self.assertEqual(prepared["videos"][0].shape[0], 2)

    def test_training_reload_xai_submission_and_video(self):
        import cv2
        import torch
        from firelab.learning import (FireClassifier, compare, config_from, evaluate,
                                      load_artifact, predict, submission, train)
        from firelab.media import explain, extract_clip, video
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            synthetic(root / "train", 6)
            synthetic(root / "test", 2, seed=99)
            manifest = root / "manifest.json"
            m = prepare(root / "train", root / "test", manifest)
            config = config_from(Path(__file__).parents[1] / "configs/smoke.json")
            classifier = FireClassifier(config)
            classifier.train()
            self.assertFalse(classifier.model.bn1.training)
            self.assertTrue(classifier.model.fc.training)
            run = root / "run"
            loss = train(config, run, manifest)
            self.assertTrue(np.isfinite(loss))
            model, artifact = load_artifact(run / "model.pth", "cpu")
            self.assertEqual(artifact["classes"], CLASSES)
            self.assertEqual(artifact["manifest_id"], m["id"])
            result = evaluate(run / "model.pth", manifest, "test", run / "test", "cpu")
            self.assertEqual(result["n"], 6)
            self.assertAlmostEqual(result["macro_f1"], np.mean([m["f1"] for m in result["per_class"].values()]))
            self.assertAlmostEqual(result["balanced_accuracy"], np.mean([m["recall"] for m in result["per_class"].values()]))
            p = predict(model, artifact, root / "test/fire/00.png")
            self.assertAlmostEqual(sum(p["probabilities"].values()), 1, places=5)
            records = explain(run / "model.pth", manifest, run / "xai", "test", 1, "cpu")
            self.assertGreaterEqual(len(records), 3)
            self.assertTrue(all((run / "xai" / r["figure"]).is_file() for r in records))
            with self.assertRaises(ValueError):
                explain(run / "model.pth", manifest, run / "bad", "train")
            with self.assertRaises(ValueError):
                submission(run / "model.pth", root / "test", root / "bad.csv")
            # Les IDs doivent être uniques sur tous les dossiers.
            flat = root / "kaggle"
            flat.mkdir()
            for i, path in enumerate(sorted((root / "test").rglob("*.png"))):
                shutil.copyfile(path, flat / f"test_{i:04d}.png")
            submission(run / "model.pth", flat, root / "submission.csv", 6, "cpu")
            with (root / "submission.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 6)
            self.assertTrue(all(row["label"] in CLASSES for row in rows))
            source = root / "input.mp4"
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 5, (96, 96))
            self.assertTrue(writer.isOpened())
            for _ in range(5):
                writer.write(np.zeros((96, 96, 3), dtype=np.uint8))
            writer.release()
            info = video(run / "model.pth", source, root / "annotated.mp4", "cpu")
            self.assertEqual(info["frames"], 5)
            cap = cv2.VideoCapture(str(root / "annotated.mp4"))
            self.assertTrue(cap.read()[0])
            self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 5)
            cap.release()
            clip = extract_clip(source, root / "clip.mp4", 0, 0.8)
            self.assertEqual(clip["frames"], 4)
            self.assertEqual(len(compare(root, root / "comparison.csv")), 1)
            self.assertTrue((run / "curves.png").exists())


if __name__ == "__main__":
    unittest.main()
