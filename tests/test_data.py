import unittest
from cotlab.data import (choose_pair, eligible_traces, last_boxed, limit_labels,
                         question_id, split_for, supervised_count)


class Tokenizer:
    eos_token_id = 99
    def apply_chat_template(self, *args, **kwargs):
        return [1, 2]
    def decode(self, *args, **kwargs):
        return "user: question; assistant:"
    def encode(self, text, **kwargs):
        return [3] * len(text)


class DataTests(unittest.TestCase):
    def test_normalized_question_group_is_stable(self):
        a, b = question_id("  Solve  X \n"), question_id("solve x")
        self.assertEqual(a, b)
        self.assertEqual(split_for(a, 7), split_for(b, 7))

    def test_labels_and_selection_exclude_invalid_and_overlength(self):
        row = {"problem": "x", "generations": ["abc", "ab", "bad", "long long long"],
               "correctness_math_verify": [True, True, False, True],
               "is_reasoning_complete": [True, True, True, True]}
        choices = eligible_traces(row, Tokenizer(), 7)
        self.assertEqual([x["trace_index"] for x in choices], [0, 1])
        self.assertEqual(choices[0]["labels"][:2], [-100, -100])
        self.assertEqual(choices[0]["labels"][-1], 99)
        pair = choose_pair(choices, "id", 17)
        self.assertEqual(pair["shortest"]["trace_index"], 1)
        self.assertEqual(pair, choose_pair(choices, "id", 17))
        row["is_reasoning_complete"] = [True]
        self.assertEqual(eligible_traces(row, Tokenizer(), 7), [])

    def test_budget_counts_shifted_labels(self):
        labels = [-100, -100, 4, 5, 6]
        result = limit_labels(labels, 2)
        self.assertEqual(result, [-100, -100, 4, 5, -100])
        self.assertEqual(supervised_count(result), 2)
        self.assertEqual(labels[-1], 6)

    def test_only_last_complete_box_is_scored(self):
        self.assertEqual(last_boxed(r"\\boxed{1} then \\boxed{\\frac{2}{3}}"), r"\\frac{2}{3}")
        self.assertIsNone(last_boxed(r"\\boxed{1"))
        self.assertIsNone(last_boxed("no final answer"))


if __name__ == "__main__":
    unittest.main()
