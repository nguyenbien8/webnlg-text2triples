"""Generate triples with the (fine-tuned) LLM and evaluate them.

Usage::

    # fine-tuned (LoRA adapter)
    python -m src.llm.predict --base Qwen/Qwen2.5-1.5B-Instruct \
        --adapter outputs/qwen_sft/adapter --output_dir outputs/qwen_sft --splits test
    # zero-/few-shot baselines (no fine-tuning)
    python -m src.llm.predict --base Qwen/Qwen2.5-1.5B-Instruct --output_dir outputs/qwen_zeroshot
    python -m src.llm.predict --base Qwen/Qwen2.5-1.5B-Instruct --few_shot 3 --output_dir outputs/qwen_3shot
"""
from __future__ import annotations

import argparse
import os
import random
import time
from typing import List, Sequence

import torch

from ..data import load_examples, save_jsonl
from ..metrics import evaluate, format_main
from ..triples import linearize
from ..utils import hardware_info, peak_gpu_memory_gb, save_json, set_seed
from .common import load_for_inference, load_tokenizer, pick_dtype
from .prompt import prompt_text


@torch.no_grad()
def generate(model, tok, texts: Sequence[str], batch_size: int = 32, max_new_tokens: int = 320,
             num_beams: int = 1, shots=(), do_sample: bool = False, temperature: float = 1.0,
             top_p: float = 1.0, num_return_sequences: int = 1, progress: bool = True) -> List[str]:
    """Batched, left-padded generation. Returns ``len(texts) * num_return_sequences`` strings."""
    tok.padding_side = "left"
    prompts = [prompt_text(tok, t, shots) for t in texts]
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))  # long first: OOM early
    out: List[List[str]] = [None] * len(prompts)  # type: ignore
    device = next(model.parameters()).device
    for bi in range(0, len(order), batch_size):
        idx = order[bi:bi + batch_size]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=do_sample,
                             temperature=temperature if do_sample else None,
                             top_p=top_p if do_sample else None, top_k=None,
                             num_beams=num_beams, num_return_sequences=num_return_sequences,
                             pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        texts_out = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for k, i in enumerate(idx):
            out[i] = [s.strip() for s in texts_out[k * num_return_sequences:(k + 1) * num_return_sequences]]
        if progress and (bi // batch_size) % 10 == 0:
            print(f"  generated {min(bi + batch_size, len(order))}/{len(order)}", flush=True)
    return [s for group in out for s in group]


def ex_dicts(examples):
    return [{"triples": e.triples, "category": e.category, "seen": e.seen, "text": e.text} for e in examples]


def run_eval(model, tok, examples, out_dir: str, split: str, tag: str, **gen_kw):
    t0 = time.time()
    preds = generate(model, tok, [e.text for e in examples], **gen_kw)
    dt = time.time() - t0
    metrics = evaluate(preds, ex_dicts(examples))
    metrics["decode_time_s"] = dt
    save_jsonl([{"id": e.id, "text": e.text, "category": e.category, "seen": e.seen, "n_triples": e.n_triples,
                 "gold": e.triples, "prediction": p} for e, p in zip(examples, preds)],
               os.path.join(out_dir, f"predictions_{split}_{tag}.jsonl"))
    save_json(metrics, os.path.join(out_dir, f"metrics_{split}_{tag}.json"))
    print(f"[{split}/{tag}] {format_main(metrics)} ({dt:.0f}s)", flush=True)
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--adapter", default=None, help="LoRA adapter dir; omit for zero/few-shot")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--splits", nargs="+", default=["test"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_new_tokens", type=int, default=320)
    ap.add_argument("--num_beams", type=int, default=1)
    ap.add_argument("--few_shot", type=int, default=0)
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    tok = load_tokenizer(args.adapter or args.base)
    model = load_for_inference(args.base, args.adapter, pick_dtype(args.dtype))
    data = load_examples(splits=tuple(set(args.splits) | ({"train"} if args.few_shot else set())))
    shots = []
    if args.few_shot:  # fixed random demonstrations from TRAIN only
        rng = random.Random(args.seed)
        shots = [{"text": e.text, "answer": linearize(e.triples)}
                 for e in rng.sample([e for e in data["train"] if 2 <= e.n_triples <= 4], args.few_shot)]
    tag = ("greedy" if args.num_beams == 1 else f"beam{args.num_beams}") + (f"_{args.few_shot}shot" if args.few_shot else "")
    res = {}
    for split in args.splits:
        exs = data[split][: args.limit] if args.limit else data[split]
        m = run_eval(model, tok, exs, args.output_dir, split, tag, batch_size=args.batch_size,
                     max_new_tokens=args.max_new_tokens, num_beams=args.num_beams, shots=shots)
        res[f"{split}_{tag}"] = m["overall"] | {"decode_time_s": m["decode_time_s"]}
    save_json({"base": args.base, "adapter": args.adapter, "few_shot": args.few_shot, "results": res,
               "peak_gpu_mem_gb": peak_gpu_memory_gb(), "hardware": hardware_info()},
              os.path.join(args.output_dir, f"predict_info_{tag}.json"))


if __name__ == "__main__":
    main()
