import json
from pathlib import Path
import tempfile
import unittest

from cotlab.train import IndexedJsonl, normalize_gradients


class TrainingTests(unittest.TestCase):
    def test_gradient_normalization_matches_token_weighted_mean(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is optional for dependency-light tests")
        parameter = torch.tensor(2.0, requires_grad=True)
        # Two microbatches have unequal supervised-token counts.
        (parameter.square() * 2).backward()
        ((parameter - 1).square() * 3).backward()
        normalize_gradients([parameter], 5)
        self.assertAlmostEqual(parameter.grad.item(), (4 * 2 + 2 * 3) / 5, places=5)

    def test_indexed_dataset_handles_unicode_and_blank_lines(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.jsonl"
            path.write_text(json.dumps({"problem": "��ѧ"}, ensure_ascii=False) + "\n\n" +
                            json.dumps({"problem": "x"}) + "\n", encoding="utf-8")
            data = IndexedJsonl(path)
            self.assertEqual(len(data), 2)
            self.assertEqual(data[0]["problem"], "��ѧ")
            self.assertEqual(data[1]["problem"], "x")


if __name__ == "__main__":
    unittest.main()
