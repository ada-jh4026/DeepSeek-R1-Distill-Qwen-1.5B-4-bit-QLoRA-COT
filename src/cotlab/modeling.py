"""Shared baseline/adapter loading so evaluation uses identical quantization."""


def load_model(model_id, revision, adapter=None, training=False, rank=16, alpha=16):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Install a CUDA-enabled PyTorch build in the project environment.")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("This configuration requires BF16 (supported by RTX 4060). Check CUDA/PyTorch setup.")
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                              bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, quantization_config=quant, torch_dtype=torch.bfloat16,
        device_map={"": 0}, attn_implementation="sdpa", low_cpu_mem_usage=True,
    )
    model.config.use_cache = not training
    if training:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                               gradient_checkpointing_kwargs={"use_reentrant": False})
        model = get_peft_model(model, LoraConfig(
            r=rank, lora_alpha=alpha, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ))
    elif adapter:
        model = PeftModel.from_pretrained(model, adapter)
    return model, tokenizer
