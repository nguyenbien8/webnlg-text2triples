"""Supervised fine-tuning (LoRA / QLoRA / full) of a <3B chat LLM for Text-to-Triples.

Usage (single GPU)::

    python -m src.llm.sft --config configs/qwen_lora.yaml --output_dir outputs/qwen_sft

Usage (2 GPUs on Kaggle, DDP)::

    torchrun --nproc_per_node 2 -m src.llm.sft --config configs/qwen_lora.yaml --output_dir outputs/qwen_sft

Outputs: adapter/ (LoRA weights + tokenizer, reloadable with PEFT),
history.json (Trainer log: train/eval loss per step), run_info.json and, when
``predict_after`` is set, predictions/metrics on validation/test.
"""
from __future__ import annotations

import argparse
import math
import os
import random

import torch
from torch.utils.data import Dataset

from ..data import load_examples
from ..triples import linearize
from ..utils import Timer, count_parameters, hardware_info, load_config, peak_gpu_memory_gb, save_json, set_seed
from .common import load_base_model, load_tokenizer, pick_dtype
from .prompt import SFTCollator, encode_sft

DEFAULTS = dict(
    model_name="Qwen/Qwen2.5-1.5B-Instruct", seed=42, dtype="auto",
    finetune="lora",                 # lora | qlora | full
    lora_r=16, lora_alpha=32, lora_dropout=0.05,
    lora_target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    max_seq_len=512, epochs=2, lr=2e-4, per_device_batch_size=8, grad_accum=2,
    warmup_ratio=0.03, scheduler="cosine", weight_decay=0.0, max_grad_norm=1.0,
    gradient_checkpointing=True, logging_steps=20, eval_steps=400, val_subset=500,
    triple_shuffle=False, train_limit=None,
    predict_after=True, predict_splits=["validation", "test"], predict_batch_size=32, max_new_tokens=320,
)


def make_training_args(**kw):
    """Build TrainingArguments, dropping keys unknown to the installed version."""
    import inspect

    from transformers import TrainingArguments

    sig = inspect.signature(TrainingArguments.__init__).parameters
    if "eval_strategy" not in sig and "evaluation_strategy" in sig:  # transformers < 4.41
        kw["evaluation_strategy"] = kw.pop("eval_strategy")
    dropped = [k for k in kw if k not in sig]
    if dropped:
        print("TrainingArguments: ignoring unsupported", dropped)
    return TrainingArguments(**{k: v for k, v in kw.items() if k in sig})


class SFTDataset(Dataset):
    def __init__(self, examples, tok, max_len, shuffle_triples=False, seed=0):
        self.ex, self.tok, self.max_len, self.shuffle = examples, tok, max_len, shuffle_triples
        self.rng = random.Random(seed)
        self.fixed = None if shuffle_triples else [self._enc(i) for i in range(len(examples))]

    def _enc(self, i):
        e = self.ex[i]
        return encode_sft(self.tok, e.text, linearize(e.triples, shuffle=self.shuffle, rng=self.rng), self.max_len)

    def __len__(self):
        return len(self.ex)

    def __getitem__(self, i):
        return self.fixed[i] if self.fixed is not None else self._enc(i)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = dict(DEFAULTS); cfg.update(load_config(args.config, args.overrides))
    out = args.output_dir
    os.makedirs(out, exist_ok=True)
    set_seed(cfg["seed"])
    timer = Timer()

    from transformers import Trainer

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    is_main = local_rank == 0
    dtype = pick_dtype(cfg["dtype"])
    tok = load_tokenizer(cfg["model_name"])
    tok.padding_side = "right"

    model = load_base_model(cfg["model_name"], dtype, load_in_4bit=cfg["finetune"] == "qlora")
    model.config.use_cache = False
    if cfg["finetune"] in ("lora", "qlora"):
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

        if cfg["finetune"] == "qlora":
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=cfg["gradient_checkpointing"])
        elif cfg["gradient_checkpointing"]:
            model.enable_input_require_grads()
        lcfg = LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"],
                          target_modules=cfg["lora_target_modules"], bias="none", task_type="CAUSAL_LM")
        model = get_peft_model(model, lcfg)
        # keep trainable (adapter) weights in fp32 for stable fp16 mixed precision
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
    elif dtype == torch.float16:
        model = model.float()  # full FT in fp16 needs fp32 master weights
    n_params = count_parameters(model)
    if is_main:
        print("parameters:", n_params)

    data = load_examples(splits=("train", "validation", "test"))
    train = data["train"]
    if cfg["train_limit"]:
        train = random.Random(cfg["seed"]).sample(train, int(cfg["train_limit"]))
    val = random.Random(cfg["seed"]).sample(data["validation"], min(cfg["val_subset"], len(data["validation"])))
    train_ds = SFTDataset(train, tok, cfg["max_seq_len"], cfg["triple_shuffle"], cfg["seed"])
    val_ds = SFTDataset(val, tok, cfg["max_seq_len"])
    lens = sorted(len(train_ds[i]["input_ids"]) for i in range(0, len(train_ds), max(1, len(train_ds) // 2000)))
    seq_stats = {"p50": lens[len(lens) // 2], "p99": lens[int(len(lens) * 0.99)], "max_sampled": lens[-1]}
    if is_main:
        print("sequence length stats (tokens):", seq_stats)

    world = int(os.environ.get("WORLD_SIZE", 1))
    steps_per_epoch = math.ceil(len(train_ds) / (cfg["per_device_batch_size"] * world * cfg["grad_accum"]))
    warmup_steps = int(cfg["warmup_ratio"] * steps_per_epoch * cfg["epochs"])
    targs = make_training_args(
        output_dir=os.path.join(out, "checkpoints"), num_train_epochs=cfg["epochs"],
        per_device_train_batch_size=cfg["per_device_batch_size"],
        per_device_eval_batch_size=cfg["per_device_batch_size"],
        gradient_accumulation_steps=cfg["grad_accum"], learning_rate=cfg["lr"],
        lr_scheduler_type=cfg["scheduler"], warmup_steps=warmup_steps,
        weight_decay=cfg["weight_decay"], max_grad_norm=cfg["max_grad_norm"],
        logging_steps=cfg["logging_steps"], eval_strategy="steps", eval_steps=cfg["eval_steps"],
        save_strategy="steps", save_steps=cfg["eval_steps"], save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        fp16=dtype == torch.float16, bf16=dtype == torch.bfloat16,
        gradient_checkpointing=cfg["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False} if cfg["gradient_checkpointing"] else None,
        ddp_find_unused_parameters=False, remove_unused_columns=False, report_to="none",
        seed=cfg["seed"], data_seed=cfg["seed"], dataloader_num_workers=2,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=SFTCollator(tok.pad_token_id))
    resume = None
    ck_dir = os.path.join(out, "checkpoints")
    if os.path.isdir(ck_dir) and any(d.startswith("checkpoint-") for d in os.listdir(ck_dir)):
        resume = True  # continue after a Kaggle session interruption
    train_res = trainer.train(resume_from_checkpoint=resume)

    if not is_main:
        return
    adapter_dir = os.path.join(out, "adapter")
    trainer.model.save_pretrained(adapter_dir)
    tok.save_pretrained(adapter_dir)
    history = trainer.state.log_history
    save_json(history, os.path.join(out, "history.json"))
    train_time = train_res.metrics.get("train_runtime", timer.elapsed())
    n_gpu = max(1, torch.cuda.device_count())
    info = {
        "model": cfg["model_name"], "finetune": cfg["finetune"], "config": cfg, "parameters": n_params,
        "best_checkpoint": trainer.state.best_model_checkpoint, "best_eval_loss": trainer.state.best_metric,
        "train_time_s": train_time, "gpu_hours": train_time * n_gpu / 3600, "n_gpu": n_gpu,
        "peak_gpu_mem_gb": peak_gpu_memory_gb(), "seq_len_stats": seq_stats,
        "effective_batch_size": cfg["per_device_batch_size"] * cfg["grad_accum"] * n_gpu,
        "train_metrics": train_res.metrics, "hardware": hardware_info(),
    }
    save_json(info, os.path.join(out, "run_info.json"))

    if cfg["predict_after"] and int(os.environ.get("WORLD_SIZE", 1)) == 1:
        from .predict import run_eval

        model = trainer.model.merge_and_unload() if hasattr(trainer.model, "merge_and_unload") else trainer.model
        model.config.use_cache = True
        model.eval()
        for split in cfg["predict_splits"]:
            m = run_eval(model, tok, data[split], out, split, "greedy",
                         batch_size=cfg["predict_batch_size"], max_new_tokens=cfg["max_new_tokens"])
            info.setdefault("results", {})[f"{split}_greedy"] = m["overall"] | {"decode_time_s": m["decode_time_s"]}
        info["total_wall_time_s"] = timer.elapsed()
        save_json(info, os.path.join(out, "run_info.json"))


if __name__ == "__main__":
    main()
