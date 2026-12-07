# Validation record

Development checks on 2026-12-07, Windows / Python 3.11.7:

- Dependency-light unittest suite: passed, including synthetic end-to-end preparation, paired IDs, holdout isolation, corruption detection, trace filtering, token-budget masking, final-answer extraction and indexed data access.
- CPU PyTorch check: token-weighted accumulated gradients match the expected mean for unequal microbatch lengths.
- Python source compilation and all CLI help entry points: passed.
- Read-only environment report: existing torch 2.9.0 is CPU-only; transformers 4.39.2; PEFT, bitsandbytes, datasets and Math-Verify are absent.

Not yet verified:

- Installation of the constrained dependency set in a fresh GPU environment.
- Live source streaming and actual R1 tokenizer/template compatibility.
- NF4 loading, GPU forward/backward, memory usage, convergence, generation and Math-Verify on the target Windows environment.
- Accuracy or efficiency improvements. No model has been trained by this project yet.

Passing unit tests is not evidence of successful GPU training. Run the documented smoke test before the full token-budget experiment. Any installation or CUDA failure should be recorded rather than replaced with a fabricated result.
