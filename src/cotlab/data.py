"""Selection and token-budget logic kept independent of GPU libraries."""
import hashlib
import random
import re
import unicodedata

INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."


def question_id(problem):
    text = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", problem)).strip().casefold()
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def split_for(qid, seed):
    value = int(hashlib.sha256(f"{seed}:{qid}".encode()).hexdigest()[:16], 16) % 100
    return "train" if value < 80 else ("val" if value < 90 else "test")


def prompt_ids(tokenizer, problem):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": problem.strip() + "\n\n" + INSTRUCTION}],
        tokenize=True, add_generation_prompt=True,
    )


def encode_trace(tokenizer, problem, trace):
    prompt = prompt_ids(tokenizer, problem)
    # Some R1 templates already open <think> in the generation prefix.
    if re.search(r"<think>\s*$", tokenizer.decode(prompt, skip_special_tokens=False)):
        trace = re.sub(r"^\s*<think>\s*", "", trace, count=1)
    completion = tokenizer.encode(trace, add_special_tokens=False)
    if tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer has no EOS token")
    if not completion or completion[-1] != tokenizer.eos_token_id:
        completion.append(tokenizer.eos_token_id)
    return {"input_ids": prompt + completion, "labels": [-100] * len(prompt) + completion}


def eligible_traces(row, tokenizer, max_length):
    traces = row.get("generations") or []
    correct = row.get("correctness_math_verify") or []
    complete = row.get("is_reasoning_complete") or []
    if not (len(traces) == len(correct) == len(complete)):
        return []
    choices, seen = [], set()
    for index, (trace, ok, done) in enumerate(zip(traces, correct, complete)):
        if ok is not True or done is not True or not isinstance(trace, str) or not trace.strip():
            continue
        if trace.strip() in seen:
            continue
        seen.add(trace.strip())
        item = encode_trace(tokenizer, row["problem"], trace)
        if len(item["input_ids"]) <= max_length and supervised_count(item["labels"]) > 0:
            choices.append({**item, "trace_index": index, "length": len(item["input_ids"]),
                            "supervised_tokens": supervised_count(item["labels"])})
    return choices


def choose_pair(choices, qid, seed):
    random_choice = random.Random(f"{seed}:{qid}").choice(choices)
    shortest = min(choices, key=lambda x: (x["length"], x["trace_index"]))
    return {"random": random_choice, "shortest": shortest}


def supervised_count(labels):
    # Causal loss shifts labels by one; position zero never contributes.
    return sum(value != -100 for value in labels[1:])


def limit_labels(labels, remaining):
    """Mask trailing targets only at the final token-budget boundary."""
    result, used = list(labels), 0
    for index in range(1, len(result)):
        if result[index] != -100:
            if used >= remaining:
                result[index] = -100
            else:
                used += 1
    return result


def last_boxed(text):
    """Extract the last balanced \\boxed{...}, including nested braces."""
    position = text.rfind("\\boxed{")
    if position < 0:
        return None
    start = position + len("\\boxed{")
    depth = 1
    for index in range(start, len(text)):
        if text[index] == "{" and (index == 0 or text[index - 1] != "\\"):
            depth += 1
        elif text[index] == "}" and (index == 0 or text[index - 1] != "\\"):
            depth -= 1
            if depth == 0:
                return text[start:index].strip() or None
    return None
