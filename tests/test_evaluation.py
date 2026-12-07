import unittest
from cotlab.compare import paired_interval
from cotlab.evaluate import final_section


class EvaluationTests(unittest.TestCase):
    def test_unclosed_reasoning_cannot_supply_a_final_answer(self):
        self.assertEqual(final_section(r"thinking \\boxed{2}", True), (None, False))
        self.assertEqual(final_section(r"thinking </think> final \\boxed{3}", True),
                         (r" final \\boxed{3}", True))

    def test_paired_bootstrap_preserves_identical_outcomes(self):
        result = paired_interval([True, False], [True, False], samples=100)
        self.assertEqual(result["accuracy_delta"], 0)
        self.assertEqual(result["paired_bootstrap_95"], [0, 0])

    def test_unpaired_results_rejected(self):
        with self.assertRaises(ValueError):
            paired_interval([True], [])


if __name__ == "__main__":
    unittest.main()
