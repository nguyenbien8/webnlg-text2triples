"""Reinforcement learning on top of SFT: GRPO with a triple-F1 reward.

GRPO (Shao et al., 2024, DeepSeekMath) removes PPO's value network: for every
prompt q we sample a group of G completions o_1..o_G from the current policy,
score them with a reward r_i and use the group-normalised advantage

    A_i = (r_i - mean(r_1..r_G)) / (std(r_1..r_G) + eps)

for every token of o_i. The loss (one on-policy update per batch, so the PPO
ratio equals 1 and clipping is inactive) is

    L = - 1/|T| sum_i sum_t [ A_i * log pi(o_i,t | q, o_i,<t)
                              - beta * KL_t(pi || pi_ref) ]

with the unbiased k3 estimator KL_t = exp(d) - d - 1, d = log pi_ref - log pi,
and pi_ref the frozen SFT model. The reward directly optimises the evaluation
metric, which teacher-forced cross-entropy only approximates:

    r = F1(parsed(o), gold)  -  format_penalty * [o is not parsable]

Usage::

    python -m src.llm.grpo --config configs/qwen_grpo.yaml --output_dir outputs/qwen_grpo
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from typing import List

import torch

from ..data import load_examples
from ..metrics import _prf
from ..triples import parse, split_triple, to_set
from ..utils import Timer, count_parameters, hardware_info, load_config, peak_gpu_memory_gb, save_json, set_seed
from .common import load_base_model, load_tokenizer, pick_dtype
from .predict import generate, run_eval
from .prompt import prompt_text

DEFAULTS = dict(
    model_name="Qwen/Qwen2.5-1.5B-Instruct", sft_adapter="outputs/qwen_sft/adapter", seed=42, dtype="auto",
    steps=300, prompts_per_step=8, num_generations=4, temperature=0.9, top_p=0.95, max_new_tokens=256,
    lr=2e-5, beta=0.04, micro_batch=4, grad_clip=1.0, format_penalty=0.5, min_triples=1,
    eval_every=50, val_subset=300, eval_batch_size=32, gradient_checkpointing=True,
    predict_after=True, predict_splits=["validation", "test"], predict_batch_size=32, predict_max_new_tokens=320,
)


def reward_fn(completion: str, gold: List[str], format_penalty: float):
    pred, ok = parse(completion)
    P, G = to_set(pred), to_set(split_triple(t) for t in gold)
    f1 = _prf(len(P & G), len(P), len(G))["f1"]
    return f1 - (0 if ok else format_penalty), f1, ok


def completion_logps(model, prompts: List[List[int]], comps: List[List[int]], pad_id: int, device):
    """Per-token log-probs of each completion given its prompt (right-padded batch)."""
    seqs = [p + c for p, c in zip(prompts, comps)]
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long, device=device)
    att = torch.zeros_like(ids)
    mask = torch.zeros((len(seqs), L - 1), dtype=torch.float32, device=device)
    for i, (p, c) in enumerate(zip(prompts, comps)):
        ids[i, :len(p) + len(c)] = torch.tensor(p + c, device=device)
        att[i, :len(p) + len(c)] = 1
        mask[i, len(p) - 1: len(p) + len(c) - 1] = 1.0  # positions predicting completion tokens
    start = min(len(p) for p in prompts) - 1                  # skip shared prompt region for memory
    logits = model(input_ids=ids, attention_mask=att).logits[:, start:-1].float()
    tgt = ids[:, start + 1:]
    logp = torch.log_softmax(logits, -1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    return logp, mask[:, start:]


def trim(ids: List[int], eos: int, pad: int) -> List[int]:
    out = []
    for t in ids:
        if t == pad and t != eos:
            break
        out.append(t)
        if t == eos:
            break
    return out or [eos]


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
    rng = random.Random(cfg["seed"])
    timer = Timer()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = pick_dtype(cfg["dtype"])

    from peft import PeftModel

    tok = load_tokenizer(cfg["sft_adapter"])
    base = load_base_model(cfg["model_name"], dtype).to(device)
    model = PeftModel.from_pretrained(base, cfg["sft_adapter"], adapter_name="default", is_trainable=True)
    if cfg["beta"] > 0:
        model.load_adapter(cfg["sft_adapter"], adapter_name="ref", is_trainable=False)
        model.set_adapter("default")
    for n, p in model.named_parameters():
        if p.requires_grad:
            p.data = p.data.float()
        if ".ref." in n:
            p.requires_grad_(False)
    if cfg["gradient_checkpointing"]:
        model.base_model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    params = [p for n, p in model.named_parameters() if p.requires_grad]
    print("parameters:", count_parameters(model), "trainable tensors:", len(params))
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.0)
    use_amp = device.type == "cuda" and dtype != torch.float32
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and dtype == torch.float16)

    data = load_examples(splits=("train", "validation", "test"))
    pool = [e for e in data["train"] if e.n_triples >= cfg["min_triples"]]
    val = random.Random(cfg["seed"]).sample(data["validation"], min(cfg["val_subset"], len(data["validation"])))
    eos, pad = tok.eos_token_id, tok.pad_token_id

    def val_f1():
        model.eval()
        preds = generate(model, tok, [e.text for e in val], batch_size=cfg["eval_batch_size"],
                         max_new_tokens=cfg["predict_max_new_tokens"], progress=False)
        tp = npred = ngold = 0
        for p, e in zip(preds, val):
            P, G = to_set(parse(p)[0]), to_set(split_triple(t) for t in e.triples)
            tp += len(P & G); npred += len(P); ngold += len(G)
        return _prf(tp, npred, ngold)["f1"]

    def snapshot():
        return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}

    history = []
    best_f1 = val_f1()
    best_state, best_step = snapshot(), 0
    history.append({"step": 0, "val_micro_f1": best_f1})
    print(f"step 0 (SFT init) val F1 {best_f1:.4f}", flush=True)

    G = cfg["num_generations"]
    for step in range(1, cfg["steps"] + 1):
        t0 = time.time()
        batch = rng.sample(pool, cfg["prompts_per_step"])
        # ---------------- 1) sample a group of G completions per prompt
        model.eval()
        with torch.no_grad(), torch.autocast(device.type, dtype=dtype, enabled=use_amp):
            tok.padding_side = "left"
            texts = [prompt_text(tok, e.text) for e in batch]
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            gen = model.generate(**enc, do_sample=True, temperature=cfg["temperature"], top_p=cfg["top_p"],
                                 top_k=None, max_new_tokens=cfg["max_new_tokens"], num_return_sequences=G,
                                 pad_token_id=pad, eos_token_id=eos, use_cache=True)
        comp_ids = [trim(row, eos, pad) for row in gen[:, enc["input_ids"].shape[1]:].tolist()]
        prompt_ids = [tok(t, add_special_tokens=False)["input_ids"] for t in texts for _ in range(G)]
        comps = tok.batch_decode(comp_ids, skip_special_tokens=True)
        golds = [e.triples for e in batch for _ in range(G)]

        # ---------------- 2) rewards and group-relative advantages
        rs = [reward_fn(c, g, cfg["format_penalty"]) for c, g in zip(comps, golds)]
        r = torch.tensor([x[0] for x in rs], dtype=torch.float32).view(-1, G)
        adv = ((r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-4)).view(-1)
        rec = {"step": step, "reward": r.mean().item(), "f1": sum(x[1] for x in rs) / len(rs),
               "format_ok": sum(x[2] for x in rs) / len(rs),
               "completion_len": sum(len(c) for c in comp_ids) / len(comp_ids),
               "frac_zero_std": (r.std(1) < 1e-6).float().mean().item()}
        keep = [i for i in range(len(comps)) if abs(adv[i].item()) > 1e-6]  # zero-advantage -> no signal
        if not keep:
            rec["skipped"] = True
            history.append(rec)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
            continue

        # ---------------- 3) policy-gradient update with KL to the SFT reference
        model.train()
        opt.zero_grad(set_to_none=True)
        n_tok = sum(len(comp_ids[i]) for i in keep)
        loss_sum = kl_sum = 0.0
        for mb in range(0, len(keep), cfg["micro_batch"]):
            idx = keep[mb: mb + cfg["micro_batch"]]
            P = [prompt_ids[i] for i in idx]; C = [comp_ids[i] for i in idx]
            A = adv[idx].to(device).unsqueeze(1)
            with torch.autocast(device.type, dtype=dtype, enabled=use_amp):
                if cfg["beta"] > 0:
                    with torch.no_grad():
                        model.set_adapter("ref")
                        ref_logp, _ = completion_logps(model, P, C, pad, device)
                        model.set_adapter("default")
                        for n_, p_ in model.named_parameters():  # set_adapter may re-enable grads
                            if ".ref." in n_:
                                p_.requires_grad_(False)
                logp, m = completion_logps(model, P, C, pad, device)
            ratio = torch.exp(logp - logp.detach())                       # = 1, carries the gradient
            pg = -(ratio * A)
            if cfg["beta"] > 0:
                d = ref_logp - logp
                kl = torch.exp(d) - d - 1
                pg = pg + cfg["beta"] * kl
                kl_sum += (kl * m).sum().item()
            loss = (pg * m).sum() / n_tok                                  # token-level mean
            scaler.scale(loss).backward()
            loss_sum += loss.item()
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(params, cfg["grad_clip"])
        scaler.step(opt); scaler.update()
        rec.update({"loss": loss_sum, "kl": kl_sum / n_tok, "grad_norm": float(gn), "time": time.time() - t0})

        if step % cfg["eval_every"] == 0 or step == cfg["steps"]:
            f1 = val_f1()
            rec["val_micro_f1"] = f1
            if f1 > best_f1:
                best_f1, best_state, best_step = f1, snapshot(), step
                model.save_pretrained(os.path.join(out, "adapter"), selected_adapters=["default"])
                tok.save_pretrained(os.path.join(out, "adapter"))
        history.append(rec)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
        save_json(history, os.path.join(out, "history.json"))

    # restore best policy (by validation F1)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n in best_state:
                p.copy_(best_state[n].to(p.device, p.dtype))
    if not os.path.isdir(os.path.join(out, "adapter")):
        model.save_pretrained(os.path.join(out, "adapter"), selected_adapters=["default"])
        tok.save_pretrained(os.path.join(out, "adapter"))
    train_time = timer.elapsed()
    info = {"model": cfg["model_name"], "method": "SFT+GRPO", "config": cfg, "best_step": best_step,
            "best_val_micro_f1_subset": best_f1, "train_time_s": train_time, "gpu_hours": train_time / 3600,
            "peak_gpu_mem_gb": peak_gpu_memory_gb(), "hardware": hardware_info()}
    save_json(info, os.path.join(out, "run_info.json"))

    if cfg["predict_after"]:
        if cfg["beta"] > 0:
            model.delete_adapter("ref")
        merged = model.merge_and_unload()
        merged.config.use_cache = True
        merged.eval()
        for split in cfg["predict_splits"]:
            m = run_eval(merged, tok, data[split], out, split, "greedy", batch_size=cfg["predict_batch_size"],
                         max_new_tokens=cfg["predict_max_new_tokens"])
            info.setdefault("results", {})[f"{split}_greedy"] = m["overall"] | {"decode_time_s": m["decode_time_s"]}
        info["total_wall_time_s"] = timer.elapsed()
        save_json(info, os.path.join(out, "run_info.json"))


if __name__ == "__main__":
    main()
