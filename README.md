# DeepSeek CoT Lab

An experiment by Jiale Hu (Carlos) on reasoning-data selection for **DeepSeek-R1-Distill-Qwen-1.5B**, designed for a single RTX 4060 with 8 GB VRAM and 16 GB system RAM.

**Question:** under the same supervised-token budget, does selecting shorter, answer-verified reasoning preserve mathematical accuracy while reducing inference length?

**Status:** implementation in progress; no GPU training or accuracy results yet. Code development uses AI assistance. All experiment claims must be backed by saved runs.

## Design

- Source: [OpenR1-Math-220k](https://huggingface.co/datasets/open-r1/OpenR1-Math-220k), default configuration.
- Baseline: unchanged R1-Distill-Qwen-1.5B, loaded with the same quantization as adapters.
- `random`: one seeded random, complete, Math-Verify-answer-correct trace per question.
- `shortest`: shortest eligible trace for the **same questions**.
- Normalized question hashes determine splits before selection. Exact normalized duplicates are removed. This does not detect semantic paraphrases or upstream pretraining overlap.
- Both policies use the same eligible questions, maximum sequence length and exact supervised-token budget. Overlength traces are excluded, never silently truncated during preparation.
- BF16 NF4 QLoRA, rank 16, microbatch 1, gradient accumulation 16, gradient checkpointing. Actual peak memory must be measured on the target computer.
- Compare answer accuracy, generated tokens, completion rate and training time. Repeat promising experiments with at least three training seeds.

The held-out evaluation is an internal, short-trace-conditioned subset of this source, not proof of contamination-free generalization. Source correctness marks validate final answers, not every reasoning step.

## Setup and commands

See [Windows setup](docs/windows.md), [experiment protocol](docs/protocol.md) and [results ledger](docs/results.md). Models, datasets, environment and outputs belong on E:; they are excluded from Git.

```powershell
python -m cotlab.doctor
python -m cotlab.prepare --config configs/local.json
python -m cotlab.train --config configs/local.json --policy random --smoke
python -m cotlab.train --config configs/local.json --policy random
python -m cotlab.train --config configs/local.json --policy shortest
python -m cotlab.evaluate --config configs/local.json --split val --run-name baseline-val
python -m cotlab.evaluate --config configs/local.json --split val --adapter runs/random-seed42/final --run-name random-val
python -m cotlab.evaluate --config configs/local.json --split val --adapter runs/shortest-seed42/final --run-name shortest-val
python -m cotlab.compare runs/baseline-val runs/random-val runs/shortest-val
```

Use validation to choose settings. Freeze settings before evaluating `--split test`. The CLI rejects existing output directories; use a fresh run name. There is no automatic model upload, paid compute or automatic deletion.

Run dependency-light checks with `python -m unittest discover -s tests -v` after installing this project. GPU integration remains a separate smoke test. See [validation record](docs/validation.md).

## Sources and attribution

- [DeepSeek-R1 / official model](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B): DeepSeek's Qwen-based distilled model; not training full DeepSeek-R1.
- [Open R1 dataset](https://huggingface.co/datasets/open-r1/OpenR1-Math-220k): Apache-2.0 metadata; follow upstream terms when redistributing data.
- [PEFT quantization guide](https://huggingface.co/docs/peft/developer_guides/quantization).
- [Math-Verify](https://github.com/huggingface/Math-Verify): evaluation dependency.

Original project code is MIT licensed. Upstream models and datasets retain their own licenses.
