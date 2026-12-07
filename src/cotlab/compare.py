"""Paired bootstrap comparisons; refuses mismatched evaluation protocols."""
import argparse
import json
from pathlib import Path
import random

from .common import read_jsonl


def paired_interval(reference, candidate, seed=42, samples=2000):
    if not reference or len(reference) != len(candidate):
        raise ValueError("Paired outcomes must have equal nonzero length")
    differences = [int(b) - int(a) for a, b in zip(reference, candidate)]
    rng = random.Random(seed)
    draws = sorted(sum(rng.choices(differences, k=len(differences))) / len(differences) for _ in range(samples))
    return {"accuracy_delta": sum(differences) / len(differences),
            "paired_bootstrap_95": [draws[int(samples * .025)], draws[min(samples - 1, int(samples * .975))]]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="Baseline evaluation directory first, then adapter evaluations")
    args = parser.parse_args()
    if len(args.runs) < 2:
        raise ValueError("Provide a baseline and at least one candidate")
    loaded = []
    for directory in args.runs:
        root = Path(directory)
        metrics = json.loads((root / "metrics.json").read_text(encoding="utf-8"))
        if metrics["status"] != "complete" or metrics["diagnostic_limit"] is not None:
            raise ValueError("Comparison requires complete, unrestricted evaluation runs")
        if metrics["score_errors"]:
            raise ValueError("Resolve scorer/reference parsing errors before making a comparison")
        rows = list(read_jsonl(root / "predictions.jsonl"))
        if len(rows) != metrics["questions"] or len({r["qid"] for r in rows}) != len(rows):
            raise ValueError("Incomplete or duplicated prediction records")
        loaded.append((directory, metrics, rows))
    _, baseline, base_rows = loaded[0]
    if baseline["adapter"] is not None:
        raise ValueError("First run must be the unchanged baseline")
    report = []
    for name, metrics, rows in loaded[1:]:
        for field in ("manifest_sha256", "eval_sha256", "model_id", "model_revision", "decoding", "split"):
            if metrics[field] != baseline[field]:
                raise ValueError(f"Evaluation protocol differs: {field}")
        if [r["qid"] for r in rows] != [r["qid"] for r in base_rows]:
            raise ValueError("Question order or identities differ")
        report.append({"run": name, "accuracy": metrics["accuracy_all"],
                       "mean_generated_tokens": metrics["mean_generated_tokens"],
                       "completion_rate": metrics["completion_rate"],
                       **paired_interval([r["correct"] for r in base_rows], [r["correct"] for r in rows])})
    print(json.dumps({"baseline": args.runs[0], "comparisons": report,
                      "note": "Intervals resample questions, not training seeds; they do not measure training variability."}, indent=2))


if __name__ == "__main__":
    main()
