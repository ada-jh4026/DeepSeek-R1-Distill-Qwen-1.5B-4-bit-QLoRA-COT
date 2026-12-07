"""Stream source rows, make paired policies, and freeze provenance."""
import argparse
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

from .common import append_jsonl, environment, file_hash, load_config, write_json
from .data import choose_pair, eligible_traces, question_id, split_for


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/local.json")
    args = parser.parse_args()
    cfg = load_config(args.config)
    from datasets import load_dataset
    from huggingface_hub import HfApi
    from transformers import AutoTokenizer

    root = Path(cfg["data_dir"])
    root.mkdir(parents=True, exist_ok=False)
    api = HfApi()
    model_sha = api.model_info(cfg["model_id"], revision=cfg["model_revision"]).sha
    data_sha = api.dataset_info(cfg["dataset_id"], revision=cfg["dataset_revision"]).sha
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"], revision=model_sha)
    source = load_dataset(cfg["dataset_id"], cfg["dataset_config"], split="train",
                          revision=data_sha, streaming=True)
    quotas = {s: cfg[f"{s}_questions"] for s in ("train", "val", "test")}
    counts, stats, seen = Counter(), Counter(), set()
    manifest = {"complete": False, "model_id": cfg["model_id"], "model_revision": model_sha,
                "dataset_id": cfg["dataset_id"], "dataset_revision": data_sha,
                "max_length": cfg["max_length"], "config": cfg, "environment": environment()}
    write_json(root / "manifest.json", manifest)
    names = ["train_random.jsonl", "train_shortest.jsonl", "val.jsonl", "test.jsonl"]
    with ExitStack() as stack:
        handles = {name: stack.enter_context((root / name).open("w", encoding="utf-8")) for name in names}
        for index, row in enumerate(source):
            if index >= cfg["scan_limit"]:
                break
            stats["scanned"] += 1
            problem, answer = row.get("problem"), row.get("answer")
            if not isinstance(problem, str) or not problem.strip() or not isinstance(answer, str) or not answer.strip():
                stats["missing_problem_or_answer"] += 1
                continue
            qid = question_id(problem)
            if qid in seen:
                stats["normalized_duplicates"] += 1
                continue
            seen.add(qid)
            split = split_for(qid, cfg["split_seed"])
            if counts[split] >= quotas[split]:
                stats["quota_full"] += 1
                continue
            choices = eligible_traces(row, tokenizer, cfg["max_length"])
            if len(choices) < 2:
                stats["fewer_than_two_eligible_traces"] += 1
                continue
            record = {"qid": qid, "problem": problem, "answer": answer, "split": split,
                      "source": row.get("source"), "problem_type": row.get("problem_type")}
            if split == "train":
                for policy, choice in choose_pair(choices, qid, cfg["selection_seed"]).items():
                    append_jsonl(handles[f"train_{policy}.jsonl"], {**record, **choice, "policy": policy})
                    stats[f"{policy}_tokens"] += choice["supervised_tokens"]
            else:
                append_jsonl(handles[f"{split}.jsonl"], record)
            counts[split] += 1
            if all(counts[s] >= quotas[s] for s in quotas):
                break
    manifest.update(counts=dict(counts), stats=dict(stats),
                    file_sha256={name: file_hash(root / name) for name in names})
    manifest["complete"] = all(counts[s] == quotas[s] for s in quotas)
    write_json(root / "manifest.json", manifest)
    print({"complete": manifest["complete"], "counts": dict(counts), "stats": dict(stats)}, flush=True)
    if not manifest["complete"]:
        raise SystemExit("Quotas unmet. Inspect manifest; increase scan_limit or reduce quotas in a NEW data_dir. Do not truncate traces.")


if __name__ == "__main__":
    main()
