"""Optional offline CUDA LoRA backend for a local causal model with a chat template."""
import json
from pathlib import Path
import sys


def train_adapter(source, output, settings, seed):
    from .core import rows

    base = Path(settings["base_model"]).expanduser().resolve()
    if not (base / "config.json").is_file():
        raise ValueError("base_model must be a local checkpoint directory")
    steps = settings["max_steps"]
    length = settings.get("max_tokens", 1024)
    if type(steps) is not int or steps < 1 or type(length) is not int or length < 32:
        raise ValueError("invalid LoRA limits")

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("LoRA requires a BF16-capable CUDA GPU")
    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        base, local_files_only=True, torch_dtype=torch.bfloat16,
    ).to("cuda")
    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16))
    model.train()
    model.config.use_cache = False
    prompts = []
    for entry in rows(source):
        messages = entry["messages"]
        prefix = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
        full = tokenizer.apply_chat_template(messages, tokenize=False)
        prompt = tokenizer.encode(prefix, add_special_tokens=False)
        ids = tokenizer.encode(full, add_special_tokens=False)
        if ids[:len(prompt)] != prompt or not len(prompt) < len(ids) <= length:
            raise ValueError("incompatible chat template or training sample exceeds token budget")
        prompts.append((ids, len(prompt)))
    if not prompts:
        raise ValueError("empty dataset")
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=2e-4)
    for step in range(steps):
        ids, prefix_length = prompts[step % len(prompts)]
        inputs = torch.tensor([ids], device="cuda")
        labels = inputs.clone()
        labels[:, :prefix_length] = -100
        loss = model(input_ids=inputs, labels=labels).loss
        if not torch.isfinite(loss).item():
            raise RuntimeError("non-finite training loss")
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    model.save_pretrained(output)
    tokenizer.save_pretrained(output)
    return {"kind": "lora", "adapter_dir": str(output), "timeout": settings.get("review_timeout", 60)}


def review(adapter, turns):
    import torch
    from peft import AutoPeftModelForCausalLM
    from transformers import AutoTokenizer

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("review requires a BF16-capable CUDA GPU")
    tokenizer = AutoTokenizer.from_pretrained(adapter, local_files_only=True)
    model = AutoPeftModelForCausalLM.from_pretrained(
        adapter, local_files_only=True, torch_dtype=torch.bfloat16,
    ).to("cuda").eval()
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "\n".join(turns)}], tokenize=False, add_generation_prompt=True,
    )
    inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to("cuda")
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=96, do_sample=False,
                                pad_token_id=tokenizer.eos_token_id)
    return json.loads(tokenizer.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True))


if __name__ == "__main__":
    if sys.argv[1] != "review":
        raise SystemExit(2)
    print(json.dumps(review(sys.argv[2], json.load(sys.stdin))))
