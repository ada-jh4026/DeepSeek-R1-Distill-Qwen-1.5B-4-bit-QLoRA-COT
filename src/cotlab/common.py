"""Small dependency-free helpers, shared by preparation and run metadata."""
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path


def load_config(path):
    with open(path, encoding="utf-8") as handle:
        cfg = json.load(handle)
    for key in ("max_length", "scan_limit", "train_questions", "val_questions",
                "test_questions", "token_budget", "gradient_accumulation", "max_new_tokens"):
        if not isinstance(cfg[key], int) or cfg[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if not 0 <= cfg["warmup_fraction"] < 1:
        raise ValueError("warmup_fraction must be in [0, 1)")
    return cfg


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def environment():
    packages = {}
    for name in ("torch", "transformers", "peft", "bitsandbytes", "datasets", "math-verify"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {"python": platform.python_version(), "platform": platform.platform(), "packages": packages}


def read_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def append_jsonl(handle, obj):
    handle.write(json.dumps(obj, ensure_ascii=False) + "\n")


def load_manifest(cfg):
    root = Path(cfg["data_dir"])
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if not manifest.get("complete"):
        raise ValueError("Preparation was incomplete; use a fresh data directory and prepare again")
    for name, expected in manifest["file_sha256"].items():
        if file_hash(root / name) != expected:
            raise ValueError(f"Prepared data changed: {name}")
    if cfg["model_id"] != manifest["model_id"] or cfg["max_length"] != manifest["max_length"]:
        raise ValueError("Model or max_length differs from preparation manifest")
    return manifest
