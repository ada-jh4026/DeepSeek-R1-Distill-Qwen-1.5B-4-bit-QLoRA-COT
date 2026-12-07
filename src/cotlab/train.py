"""Single-GPU QLoRA with an exact supervised-token budget."""
import argparse
import json
from pathlib import Path
import random
import time

from .common import append_jsonl, environment, file_hash, load_config, load_manifest, write_json
from .data import limit_labels, supervised_count


def normalize_gradients(parameters, tokens):
    if tokens <= 0:
        raise ValueError("Gradient window must contain supervised tokens")
    for parameter in parameters:
        if parameter.grad is not None:
            parameter.grad.div_(tokens)


class IndexedJsonl:
    """Store offsets rather than the whole tokenized dataset in system RAM."""
    def __init__(self, path):
        self.path, self.offsets = path, []
        with open(path, "rb") as handle:
            while True:
                offset = handle.tell()
                line = handle.readline()
                if not line:
                    break
                if line.strip():
                    self.offsets.append(offset)

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, index):
        with open(self.path, "rb") as handle:
            handle.seek(self.offsets[index])
            return json.loads(handle.readline())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/local.json")
    parser.add_argument("--policy", choices=["random", "shortest"], required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    manifest = load_manifest(cfg)
    seed = cfg["seed"] if args.seed is None else args.seed
    run = Path(cfg["runs_dir"]) / f"{args.policy}-seed{seed}{'-smoke' if args.smoke else ''}"
    run.mkdir(parents=True, exist_ok=False)
    path = Path(cfg["data_dir"]) / f"train_{args.policy}.jsonl"
    data = IndexedJsonl(path)
    if len(data) == 0:
        raise ValueError("Training data is empty")
    import torch
    from transformers import set_seed
    from .modeling import load_model

    set_seed(seed)
    model, tokenizer = load_model(cfg["model_id"], manifest["model_revision"], training=True,
                                  rank=cfg["lora_rank"], alpha=cfg["lora_alpha"])
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg["learning_rate"], weight_decay=0.0, foreach=False)
    budget = min(4096, cfg["token_budget"]) if args.smoke else cfg["token_budget"]
    metadata = {"status": "running", "policy": args.policy, "seed": seed, "smoke": args.smoke,
                "config": cfg, "model_revision": manifest["model_revision"],
                "dataset_revision": manifest["dataset_revision"], "train_sha256": file_hash(path),
                "manifest_sha256": file_hash(Path(cfg["data_dir"]) / "manifest.json"),
                "token_budget": budget, "environment": environment(),
                "gpu": torch.cuda.get_device_name(0),
                "trainable_parameters": sum(p.numel() for p in params)}
    write_json(run / "run.json", metadata)
    torch.cuda.reset_peak_memory_stats()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    rng = random.Random(seed)
    total, steps, epochs, window_tokens, window_loss, micro = 0, 0, 0, 0, 0.0, 0
    started = time.perf_counter()
    try:
        with (run / "train_log.jsonl").open("w", encoding="utf-8") as log:
            while total < budget:
                order = list(range(min(32, len(data)) if args.smoke else len(data)))
                rng.shuffle(order)
                epochs += 1
                for index in order:
                    row = data[index]
                    if row.get("split") != "train" or row.get("policy") != args.policy:
                        raise ValueError("Training record has an incorrect split or policy")
                    ids = row["input_ids"]
                    if len(ids) > cfg["max_length"]:
                        raise ValueError("Overlength example: regenerate prepared data")
                    labels = limit_labels(row["labels"], budget - total)
                    n = supervised_count(labels)
                    if n <= 0:
                        raise ValueError("Example has no supervised causal targets")
                    inputs = torch.tensor([ids], dtype=torch.long, device="cuda")
                    targets = torch.tensor([labels], dtype=torch.long, device="cuda")
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        result = model(input_ids=inputs, attention_mask=torch.ones_like(inputs), labels=targets)
                        loss = result.loss.float()
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Non-finite training loss")
                    # Reduce peak retained memory before the next forward pass.
                    (loss * n).backward()
                    window_loss += loss.detach().item() * n
                    window_tokens += n
                    total += n
                    micro += 1
                    del result, loss, inputs, targets
                    if micro == cfg["gradient_accumulation"] or total == budget:
                        normalize_gradients(params, window_tokens)
                        grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                        progress = total / budget
                        warmup = cfg["warmup_fraction"]
                        factor = min(progress / warmup, 1.0) if warmup else 1.0
                        if progress > warmup:
                            factor = max(0.1, (1.0 - progress) / (1.0 - warmup))
                        for group in optimizer.param_groups:
                            group["lr"] = cfg["learning_rate"] * factor
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                        steps += 1
                        entry = {"step": steps, "supervised_tokens": total,
                                 "loss": window_loss / window_tokens,
                                 "grad_norm": float(grad_norm), "lr": optimizer.param_groups[0]["lr"],
                                 "elapsed_seconds": time.perf_counter() - started}
                        append_jsonl(log, entry)
                        log.flush()
                        print(entry, flush=True)
                        micro, window_tokens, window_loss = 0, 0, 0.0
                    if total == budget:
                        break
        model.save_pretrained(run / "final", safe_serialization=True)
        tokenizer.save_pretrained(run / "final")
        metadata.update(status="complete", supervised_tokens=total, optimizer_steps=steps, epochs_started=epochs)
    except Exception as exc:
        metadata.update(status="failed", error=str(exc), supervised_tokens=total, optimizer_steps=steps)
        raise
    finally:
        metadata.update(elapsed_seconds=time.perf_counter() - started,
                        peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                        peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30)
        write_json(run / "run.json", metadata)


if __name__ == "__main__":
    main()
