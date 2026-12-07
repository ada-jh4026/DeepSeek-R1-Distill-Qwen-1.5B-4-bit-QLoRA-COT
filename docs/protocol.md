# Protocol

1. Resolve dataset and model revisions to immutable SHAs and record them in the preparation manifest.
2. Hash normalized question text with a fixed split seed: 80% train, 10% validation, 10% test. Deduplicate by normalized question, not trace. Stop after quotas are reached or the scan limit; fail clearly if quotas are unmet.
3. Accept only traces with aligned `correctness_math_verify == true` and `is_reasoning_complete == true`; do not use LLM-judge-only traces. Require a nonempty reference answer. These are source-provided labels, not independent verification.
4. Tokenize prompt and completion using the pinned model tokenizer. Include EOS. Filter full sequences exceeding max_length. Require at least two distinct eligible traces so random and shortest selection have a meaningful comparison.
5. Use exactly the same eligible question IDs for both policies. Save tokenized examples and policy choices. Holdout questions satisfy the same eligibility rule, so this is a restricted population; report retention and coverage.
6. Train each policy from the same base with the same seed, learning-rate schedule expressed in supervised-token progress, and target token budget. Loss excludes prompts and padding. The final microbatch masks trailing labels to meet the budget exactly; only this final optimization boundary may supervise a partial trace. Gradient accumulation is normalized by actual supervised tokens.
7. Compare validation before final test. Save raw generations, final-answer Math-Verify decisions, reference parse failures, length limits and environment metadata. Missing/invalid answers count as failures in all-example accuracy; also report scorable-reference accuracy. Enforce a boxed final answer to avoid scoring an intermediate expression.
8. Final evaluation uses the same prompt, quantization, decoding and output cap for all runs. Greedy decoding is a controlled comparison, not a reproduction of DeepSeek's published sampling scores. Reaching the cap is reported separately from EOS completion.
9. Use paired question outcomes, multiple training seeds and bootstrap intervals before making strong claims. Internal holdout overlap with upstream model training is unknown. This project does not claim a novel algorithm or state-of-the-art performance.

For a later external benchmark, audit overlap with the source and keep it untouched during tuning. Long-trace generalization is a separate experiment.

Preparation scans the published stream in source order and fills hash-defined split quotas. This is not a globally uniform sample of the source corpus; the scanned prefix and stopping limit affect source/topic coverage. Inspect manifest retention counts before scaling up. If 2,000 eligible training questions cannot be found within the scan limit, start a clearly labeled pilot with smaller quotas in a new data directory.
