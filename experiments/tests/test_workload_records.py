import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from experiments.harness.records import sha256, write_json
from experiments.harness.workload import grade, load_conversation, load_frozen_set, normalize
from experiments.scripted.generate import generate


class WorkloadTests(unittest.TestCase):
    def test_artifacts_do_not_mark_experiment_code_dirty(self):
        from experiments.harness import records

        self.assertTrue(hasattr(records, "experiment_git_dirty"))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subprocess.run(["git", "init", "-q", directory], check=True)
            (root / "data/raw").mkdir(parents=True)
            (root / "data/raw/run.json").touch()
            (root / "experiments/rq1/results/long").mkdir(parents=True)
            (root / "experiments/rq1/results/long/plot.png").touch()
            self.assertFalse(records.experiment_git_dirty(root))
            (root / "experiments/rq1/analyze.py").touch()
            self.assertTrue(records.experiment_git_dirty(root))

    def test_normalized_exact_match(self):
        self.assertEqual(normalize("  ＯＲＢＩＴ\u00a0  Blue. "), "orbit blue")
        self.assertTrue(grade('“Pin-07”.', "pin-07"))
        self.assertFalse(grade("It is pin-07", "pin-07"))
        self.assertFalse(grade("pin 07", "pin-07"))
        self.assertIsNone(grade("anything", None))

    def test_generation_and_frozen_validation(self):
        drafts = generate(42)
        self.assertEqual(drafts, generate(42))
        self.assertNotEqual(drafts, generate(43))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "draft.json"
            write_json(path, drafts[0])
            with self.assertRaisesRegex(ValueError, "frozen"):
                load_conversation(path)
            conversation = load_conversation(path, require_frozen=False)
            for length in (10, 20, 40):
                self.assertEqual(
                    [t.position for t in conversation.turns[length-3:length]],
                    ["early", "middle", "recent"],
                )

    def test_immutable_publication(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "runs" / "run.json"
            write_json(path, {"energy": 4.5})
            with self.assertRaises(FileExistsError):
                write_json(path, {"energy": 1})
            self.assertEqual(json.loads(path.read_text()), {"energy": 4.5})
            self.assertEqual(list(path.parent.iterdir()), [path])


    def test_frozen_set_requires_every_draft_and_matching_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            draft_path = write_json(directory / "a.draft.json", generate(42)[0])
            verified = {"model_sha256": "pinned", "llama_version": "build"}
            with self.assertRaisesRegex(ValueError, "Freeze all"):
                load_frozen_set(directory, verified)
            payload = json.loads(draft_path.read_text())
            for turn in payload["turns"]:
                turn["assistant"] = "reviewed reply"
            payload["freeze"] = {**verified, "source_sha256": sha256(draft_path)}
            path = write_json(directory / "a.frozen.json", payload)
            files, conversations = load_frozen_set(directory, verified)
            self.assertEqual(files, [path])
            self.assertEqual(conversations[0].id, "text")
            with self.assertRaisesRegex(ValueError, "provenance"):
                load_frozen_set(directory, {**verified, "llama_version": "old"})
