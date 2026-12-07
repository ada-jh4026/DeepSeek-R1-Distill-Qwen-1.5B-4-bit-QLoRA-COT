"""Save one greedy generation per held-out question and verify final answers."""
import argparse
import json
from pathlib import Path
import time

from .common import (append_jsonl, environment, file_hash, load_config,
                     load_manifest, read_jsonl, write_json)
from .data import last_boxed, prompt_ids


def score_answer(reference, final_text):
    from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify
    extraction = (LatexExtractionConfig(), ExprExtractionConfig())
    # Restrict prediction parsing to the last boxed final expression.
    final = last_boxed(final_text) if final_text is not None else None
    try:
        gold = parse(reference, extraction_config=extraction)
        if not gold:
            gold = parse("$" + reference + "$", extraction_config=extraction)
        if not gold:
            return {"correct": False, "gold_parseable": False, "score_error": "reference_parse_failed"}
        pred = parse("$" + final + "$", extraction_config=extraction) if final else []
        return {"correct": bool(pred and verify(gold, pred)), "gold_parseable": True,
                "score_error": None, "boxed_answer": final}
    except Exception as exc:
        return {"correct": False, "gold_parseable": False, "score_error": str(exc)}


def final_section(text, prompt_opens_think):
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1], True
    if prompt_opens_think or "<think>" in text:
        return None, False
    return text, True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/local.json")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--adapter")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--limit", type=int, help="Diagnostic subset only; not a final result")
    args = parser.parse_args()
    cfg = load_config(args.config)
    manifest = load_manifest(cfg)
    if Path(args.run_name).name != args.run_name or args.run_name in (".", ".."):
        raise ValueError("run-name must be a single directory name")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("limit must be positive")
    manifest_sha = file_hash(Path(cfg["data_dir"]) / "manifest.json")
    adapter_run = None
    if args.adapter:
        adapter_path = Path(args.adapter)
        adapter_run = json.loads((adapter_path.parent / "run.json").read_text(encoding="utf-8"))
        if adapter_run.get("status") != "complete" or adapter_run.get("smoke"):
            raise ValueError("Only completed non-smoke adapters can enter the experiment comparison")
        if adapter_run["manifest_sha256"] != manifest_sha:
            raise ValueError("Adapter was trained on a different preparation manifest")
    out = Path(cfg["runs_dir"]) / args.run_name
    out.mkdir(parents=True, exist_ok=False)
    import torch
    from transformers import set_seed
    from .modeling import load_model

    set_seed(cfg["eval_seed"])
    model, tokenizer = load_model(cfg["model_id"], manifest["model_revision"], adapter=args.adapter)
    model.eval()
    input_path = Path(cfg["data_dir"]) / f"{args.split}.jsonl"
    metadata = {"status": "running", "split": args.split, "diagnostic_limit": args.limit,
                "adapter": args.adapter, "training_run": adapter_run,
                "manifest_sha256": manifest_sha, "eval_sha256": file_hash(input_path),
                "model_id": cfg["model_id"], "model_revision": manifest["model_revision"],
                "decoding": {"do_sample": False, "max_new_tokens": cfg["max_new_tokens"],
                             "seed": cfg["eval_seed"], "quantization": "NF4-double-BF16"},
                "environment": environment(), "gpu": torch.cuda.get_device_name(0)}
    write_json(out / "metrics.json", metadata)
    total, correct, scorable, errors, eos_count, complete_count, token_sum = 0, 0, 0, 0, 0, 0, 0
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    try:
        with (out / "predictions.jsonl").open("w", encoding="utf-8") as handle:
            for index, row in enumerate(read_jsonl(input_path)):
                if args.limit is not None and index >= args.limit:
                    break
                if row.get("split") != args.split:
                    raise ValueError("Evaluation record has an incorrect split")
                ids = prompt_ids(tokenizer, row["problem"])
                if len(ids) + cfg["max_new_tokens"] > model.config.max_position_embeddings:
                    raise ValueError("Requested generation exceeds the model context window")
                inputs = torch.tensor([ids], dtype=torch.long, device="cuda")
                tick = time.perf_counter()
                with torch.inference_mode():
                    outputs = model.generate(
                        input_ids=inputs, attention_mask=torch.ones_like(inputs), do_sample=False,
                        max_new_tokens=cfg["max_new_tokens"], eos_token_id=tokenizer.eos_token_id,
                        pad_token_id=tokenizer.pad_token_id, use_cache=True,
                    )
                torch.cuda.synchronize()
                generation_seconds = time.perf_counter() - tick
                generated = outputs[0, len(ids):].tolist()
                text = tokenizer.decode(generated, skip_special_tokens=False)
                final_text, reasoning_closed = final_section(
                    text, "<think>" in tokenizer.decode(ids, skip_special_tokens=False).rsplit("<��Assistant��>", 1)[-1]
                )
                ended = bool(generated and generated[-1] == tokenizer.eos_token_id)
                scored = score_answer(row["answer"], final_text)
                completed = bool(ended and reasoning_closed and last_boxed(final_text or ""))
                record = {**row, **scored, "generated_text": text, "generated_tokens": len(generated),
                          "ended_with_eos": ended, "reasoning_closed": reasoning_closed,
                          "completed": completed, "hit_output_cap": not ended and len(generated) >= cfg["max_new_tokens"],
                          "generation_seconds": generation_seconds}
                append_jsonl(handle, record)
                handle.flush()
                total += 1
                correct += int(scored["correct"])
                scorable += int(scored["gold_parseable"])
                errors += int(scored["score_error"] is not None)
                eos_count += int(ended)
                complete_count += int(completed)
                token_sum += len(generated)
                print({"questions": total, "correct": correct, "generated_tokens": len(generated)}, flush=True)
                del inputs, outputs
        if not total:
            raise ValueError("Evaluation set is empty")
        metadata.update(status="complete", questions=total, correct=correct,
                        accuracy_all=correct / total, gold_parseable=scorable,
                        accuracy_scorable=correct / scorable if scorable else None,
                        score_errors=errors, mean_generated_tokens=token_sum / total,
                        eos_rate=eos_count / total, completion_rate=complete_count / total)
    except Exception as exc:
        metadata.update(status="failed", error=str(exc), questions=total)
        raise
    finally:
        metadata.update(elapsed_seconds=time.perf_counter() - started,
                        peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                        peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30)
        write_json(out / "metrics.json", metadata)


if __name__ == "__main__":
    main()
