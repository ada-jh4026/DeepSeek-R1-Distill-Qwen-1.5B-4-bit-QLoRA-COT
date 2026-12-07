"""End-to-end preparation using synthetic rows; no Hub access or GPU."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from cotlab.common import load_manifest
from cotlab.data import question_id, split_for
from cotlab.prepare import main
from test_data import Tokenizer


class PrepareTests(unittest.TestCase):
    def test_paired_files_holdout_isolation_and_integrity(self):
        questions = {}
        for number in range(1000):
            problem = f"Find x for problem {number}"
            split = split_for(question_id(problem), 2026)
            questions.setdefault(split, problem)
            if len(questions) == 3:
                break
        rows = [{"problem": problem, "answer": "2", "generations": ["abc", "ab"],
                 "correctness_math_verify": [True, True], "is_reasoning_complete": [True, True]}
                for problem in questions.values()]
        rows.insert(1, rows[0])  # Exact duplicate must not create another question.
        api = SimpleNamespace(model_info=lambda *a, **k: SimpleNamespace(sha="model-sha"),
                              dataset_info=lambda *a, **k: SimpleNamespace(sha="data-sha"))
        dependencies = {
            "datasets": SimpleNamespace(load_dataset=lambda *a, **k: iter(rows)),
            "huggingface_hub": SimpleNamespace(HfApi=lambda: api),
            "transformers": SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: Tokenizer())),
        }
        with tempfile.TemporaryDirectory() as directory:
            cfg = json.loads(Path("configs/local.json").read_text())
            cfg.update(data_dir=str(Path(directory) / "prepared"), train_questions=1, val_questions=1,
                       test_questions=1, scan_limit=10, max_length=20)
            config_path = Path(directory) / "config.json"
            config_path.write_text(json.dumps(cfg), encoding="utf-8")
            with patch.dict(sys.modules, dependencies), patch.object(sys, "argv", ["prepare", "--config", str(config_path)]):
                with contextlib.redirect_stdout(io.StringIO()):
                    main()
            manifest = load_manifest(cfg)
            self.assertEqual(manifest["counts"], {"train": 1, "val": 1, "test": 1})
            root = Path(cfg["data_dir"])
            random_row = json.loads((root / "train_random.jsonl").read_text())
            short_row = json.loads((root / "train_shortest.jsonl").read_text())
            self.assertEqual(random_row["qid"], short_row["qid"])
            self.assertLessEqual(short_row["length"], random_row["length"])
            val = json.loads((root / "val.jsonl").read_text())
            test = json.loads((root / "test.jsonl").read_text())
            self.assertEqual(len({random_row["qid"], val["qid"], test["qid"]}), 3)
            self.assertNotIn("input_ids", test)
            (root / "val.jsonl").write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Prepared data changed"):
                load_manifest(cfg)


if __name__ == "__main__":
    unittest.main()
