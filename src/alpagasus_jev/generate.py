"""Generate Alpaca-style responses from a LoRA fine-tune for pairwise eval."""

from __future__ import annotations

from typing import Any

from .train import format_alpaca_prompt


def generate_responses(
    *,
    base_model: str,
    adapter_dir: str,
    prompts: list[dict[str, str]],
    max_new_tokens: int = 512,
    temperature: float = 0.0,
) -> dict[str, str]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(adapter_dir, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=dtype,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(model, adapter_dir)
    model.eval()

    out: dict[str, str] = {}
    for idx, item in enumerate(prompts):
        prompt = format_alpaca_prompt(item)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
            "do_sample": temperature > 0,
        }
        if temperature > 0:
            gen_kwargs["temperature"] = temperature
        with torch.no_grad():
            output_ids = model.generate(**inputs, **gen_kwargs)
        completion = tokenizer.decode(
            output_ids[0][inputs["input_ids"].shape[-1] :],
            skip_special_tokens=True,
        ).strip()
        out[str(idx)] = completion
    return out
