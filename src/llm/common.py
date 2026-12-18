"""Model / tokenizer loading shared by SFT, GRPO and prediction."""
from __future__ import annotations

import os
from typing import Optional

import torch


def pick_dtype(name: str = "auto") -> torch.dtype:
    """bf16 only on GPUs with native bf16 tensor cores (Ampere+, compute capability >= 8).
    ``torch.cuda.is_bf16_supported()`` also returns True on T4 (sm_75), where bf16 is
    emulated and several times slower than fp16, so it must not be used to decide."""
    if name == "float32" or not torch.cuda.is_available():
        return torch.float32
    native_bf16 = torch.cuda.get_device_capability()[0] >= 8
    if name == "bfloat16" or (name == "auto" and native_bf16):
        return torch.bfloat16
    return torch.float16  # T4 / P100 (Kaggle)


def load_tokenizer(name_or_path: str):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name_or_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_base_model(name: str, dtype: torch.dtype, load_in_4bit: bool = False,
                    device_map: Optional[dict] = None):
    from transformers import AutoModelForCausalLM

    kw = {}
    if load_in_4bit:  # QLoRA
        from transformers import BitsAndBytesConfig

        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype)
        kw["device_map"] = device_map or {"": int(os.environ.get("LOCAL_RANK", 0))}
    elif device_map is not None:
        kw["device_map"] = device_map
    try:  # transformers >= 4.56 / 5.x
        return AutoModelForCausalLM.from_pretrained(name, dtype=dtype, **kw)
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype, **kw)


def load_for_inference(base: str, adapter: Optional[str], dtype: torch.dtype, merge: bool = True):
    """Base model (+ optional LoRA adapter, merged for faster generation)."""
    model = load_base_model(base, dtype)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
        if merge:
            model = model.merge_and_unload()
    model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    return model
