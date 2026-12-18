"""Train the from-scratch Transformer for Text-to-Triples on WebNLG+ 2020.

Usage::

    python -m src.transformer.train --config configs/transformer_base.yaml \
        --output_dir outputs/transformer_base [key=value ...]

Writes to ``output_dir``: tokenizer.json, config.json, best.pt, last.pt,
history.json (step & epoch losses), predictions_{split}_{decoding}.jsonl,
metrics_{split}_{decoding}.json and run_info.json (params, time, hardware).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from ..data import load_examples, save_jsonl
from ..metrics import evaluate, format_main
from ..triples import linearize, split_triple
from ..utils import Timer, count_parameters, hardware_info, load_config, peak_gpu_memory_gb, save_json, set_seed
from .decoding import beam_search, greedy_decode
from .model import Seq2SeqTransformer, TransformerConfig
from .tokenizer import BPETokenizer

DEFAULTS = dict(
    seed=42, vocab_size=16000, max_src_len=192, max_tgt_len=256,
    d_model=512, n_heads=8, n_encoder_layers=6, n_decoder_layers=6, d_ff=2048,
    dropout=0.1, attn_dropout=0.1, norm_position="post", norm_type="layernorm",
    pos_encoding="sinusoidal", ffn_type="relu", tie_embeddings=True,
    batch_size=64, epochs=40, warmup_steps=4000, lr_factor=1.0, lr_schedule="noam",
    max_lr=7e-4, adam_betas=[0.9, 0.98], adam_eps=1e-9, weight_decay=0.0,
    label_smoothing=0.1, grad_clip=1.0, amp=True,
    triple_shuffle=False,      # improvement: random triple-order permutation per epoch
    copy=False,                # improvement: pointer-generator copy mechanism
    target_surface=False,      # train on surface names ("Alan Bean") so they can be copied token-by-token
    entity_sub=0.0,            # prob. of replacing the entities of a training pair by random pseudo-names
    eval_every=2, patience=5, val_decode_limit=None,
    test_decodings=["greedy", "beam"], beam_size=4, length_penalty=0.6,
    eval_batch_size=128, log_every=50, train_limit=None, num_workers=0, resume=True,
)


# ============================================================== data
class Batcher:
    """Length-bucketed random batches; targets are re-linearised every epoch so
    that the triple order can be permuted (``triple_shuffle``)."""

    def __init__(self, examples, tok: BPETokenizer, cfg, train: bool):
        self.ex, self.tok, self.cfg, self.train = examples, tok, cfg, train
        self.src = tok.encode_batch([e.text for e in examples], cfg["max_src_len"])
        self.rng = random.Random(cfg["seed"])

    def __len__(self):
        return math.ceil(len(self.ex) / self.cfg["batch_size"])

    def _batches(self, order: List[int], bs: int):
        return [order[i:i + bs] for i in range(0, len(order), bs)]

    def __iter__(self):
        bs = self.cfg["batch_size"] if self.train else self.cfg["eval_batch_size"]
        idx = list(range(len(self.ex)))
        if self.train:
            self.rng.shuffle(idx)
            chunk = bs * 50  # sort inside large chunks -> similar lengths per batch
            idx = [i for c in range(0, len(idx), chunk)
                   for i in sorted(idx[c:c + chunk], key=lambda j: len(self.src[j]))]
            batches = self._batches(idx, bs)
            self.rng.shuffle(batches)
        else:
            batches = self._batches(idx, bs)
        for b in batches:
            yield self.collate(b)

    def collate(self, b):
        shuffle = self.train and self.cfg["triple_shuffle"]
        p_sub = self.cfg.get("entity_sub", 0.0) if self.train else 0.0
        src, tgts = [], []
        for i in b:
            text, triples = self.ex[i].text, self.ex[i].triples
            if p_sub and self.rng.random() < p_sub:
                text, triples = substitute_entities(text, triples, self.rng)
                src.append(self.tok.encode_batch([text], self.cfg["max_src_len"])[0])
            else:
                src.append(self.src[i])
            tgts.append(target_text(triples, self.cfg, shuffle=shuffle, rng=self.rng))
        tgt = self.tok.encode_batch(tgts, self.cfg["max_tgt_len"] + 1, add_bos=True)  # BOS ... EOS
        return pad(src, self.tok.pad_id), pad(tgt, self.tok.pad_id), b


# ---------------------------------------------------------- entity substitution
_CONS, _VOWELS = "bcdfghjklmnprstvwz", "aeiou"


def pseudo_name(rng: random.Random) -> str:
    """A random, pronounceable name of 1-3 words, e.g. 'Moraveki Tulan'."""
    words = []
    for _ in range(rng.choice([1, 1, 2, 2, 3])):
        w = "".join(rng.choice(_CONS) + rng.choice(_VOWELS) for _ in range(rng.randint(2, 4)))
        words.append(w.capitalize())
    return " ".join(words)


def substitute_entities(text: str, triples, rng: random.Random):
    """Replace every entity (subject / non-literal object) whose surface form occurs
    verbatim in the text by the same random pseudo-name in the text and in the
    triples. The model then cannot rely on a memorised entity inventory and must
    copy names from the input (an online form of WebNLG delexicalisation)."""
    triples = [split_triple(t) if isinstance(t, str) else tuple(t) for t in triples]
    ents = {}
    for s, _, o in triples:
        for e in (s, o):
            if e in ents or _LITERAL.match(e):
                continue
            surf = e.replace("_", " ")
            if len(surf) >= 3 and re.search(r"(?<!\w)" + re.escape(surf) + r"(?!\w)", text):
                ents[e] = surf
    if not ents:
        return text, triples
    fake = {e: pseudo_name(rng) for e in ents}
    surf2fake = {ents[e]: fake[e] for e in ents}
    pat = re.compile(r"(?<!\w)(" + "|".join(re.escape(s) for s in sorted(surf2fake, key=len, reverse=True)) + r")(?!\w)")
    text = pat.sub(lambda m: surf2fake[m.group(1)], text)
    sub = lambda e: fake[e].replace(" ", "_") if e in fake else e
    return text, [(sub(s), p, sub(o)) for s, p, o in triples]


def target_text(triples, cfg, shuffle=False, rng=None) -> str:
    t = linearize(triples, shuffle=shuffle, rng=rng)
    return t.replace("_", " ") if cfg.get("target_surface") else t


_LITERAL = re.compile(r'^["+\-\d]')


def restore_ids(text: str) -> str:
    """Map surface-form output back to DBpedia-style ids: spaces -> underscores in
    subjects and in non-literal objects (literals start with a quote, a sign or a digit)."""
    out = []
    for line in text.split("\n"):
        parts = [p.strip() for p in line.split("|")]
        if len(parts) != 3:
            out.append(line)
            continue
        s, p, o = parts
        s = s.replace(" ", "_")
        if not _LITERAL.match(o):
            o = o.replace(" ", "_")
        out.append(f"{s} | {p} | {o}")
    return "\n".join(out)


def pad(seqs, pad_id):
    L = max(len(s) for s in seqs)
    return torch.tensor([s + [pad_id] * (L - len(s)) for s in seqs], dtype=torch.long)


# ============================================================== schedule
def lr_at(step: int, cfg) -> float:
    step = max(step, 1)
    if cfg["lr_schedule"] == "noam":  # lrate = d^-0.5 * min(step^-0.5, step * warmup^-1.5)
        return cfg["lr_factor"] * cfg["d_model"] ** -0.5 * min(step ** -0.5, step * cfg["warmup_steps"] ** -1.5)
    # linear warmup + cosine decay to 0
    total = cfg["_total_steps"]
    if step < cfg["warmup_steps"]:
        return cfg["max_lr"] * step / cfg["warmup_steps"]
    prog = min(1.0, (step - cfg["warmup_steps"]) / max(1, total - cfg["warmup_steps"]))
    return cfg["max_lr"] * 0.5 * (1 + math.cos(math.pi * prog))


# ============================================================== eval
@torch.no_grad()
def eval_loss(model, batcher, device, pad_id, amp) -> float:
    model.eval()
    tot, n = 0.0, 0
    for src, tgt, _ in batcher:
        src, tgt = src.to(device), tgt.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits = model(src, tgt[:, :-1])
        loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1),
                               ignore_index=pad_id, reduction="sum")
        tot += loss.item()
        n += (tgt[:, 1:] != pad_id).sum().item()
    return tot / max(1, n)


@torch.no_grad()
def decode_split(model, examples, tok, cfg, device, method="greedy") -> List[str]:
    model.eval()
    outs: List[str] = []
    src_all = tok.encode_batch([e.text for e in examples], cfg["max_src_len"])
    order = sorted(range(len(examples)), key=lambda i: len(src_all[i]))
    res = [None] * len(examples)
    bs = cfg["eval_batch_size"] if method == "greedy" else max(1, cfg["eval_batch_size"] // cfg["beam_size"])
    for i in range(0, len(order), bs):
        ids = order[i:i + bs]
        src = pad([src_all[j] for j in ids], tok.pad_id).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=cfg["amp"]):
            if method == "greedy":
                out = greedy_decode(model, src, tok.bos_id, tok.eos_id, tok.pad_id, cfg["max_tgt_len"])
            else:
                out = beam_search(model, src, tok.bos_id, tok.eos_id, tok.pad_id, cfg["max_tgt_len"],
                                  cfg["beam_size"], cfg["length_penalty"])
        for j, row in zip(ids, out.tolist()):
            res[j] = tok.decode(row)
            if cfg.get("target_surface"):
                res[j] = restore_ids(res[j])
    outs.extend(res)
    return outs


def ex_dicts(examples):
    return [{"triples": e.triples, "category": e.category, "seen": e.seen, "text": e.text} for e in examples]


def write_predictions(path, examples, preds):
    save_jsonl([{"id": e.id, "text": e.text, "category": e.category, "seen": e.seen,
                 "n_triples": e.n_triples, "gold": e.triples, "prediction": p}
                for e, p in zip(examples, preds)], path)


# ============================================================== main
def build_model(cfg, vocab_size, pad_id) -> Seq2SeqTransformer:
    mcfg = TransformerConfig(
        vocab_size=vocab_size, d_model=cfg["d_model"], n_heads=cfg["n_heads"],
        n_encoder_layers=cfg["n_encoder_layers"], n_decoder_layers=cfg["n_decoder_layers"],
        d_ff=cfg["d_ff"], dropout=cfg["dropout"], attn_dropout=cfg["attn_dropout"],
        max_len=max(cfg["max_src_len"], cfg["max_tgt_len"]) + 8, pad_id=pad_id,
        norm_position=cfg["norm_position"], norm_type=cfg["norm_type"],
        pos_encoding=cfg["pos_encoding"], ffn_type=cfg["ffn_type"], tie_embeddings=cfg["tie_embeddings"],
        copy=bool(cfg.get("copy", False)))
    return Seq2SeqTransformer(mcfg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("overrides", nargs="*", help="key=value overrides")
    args = ap.parse_args()

    cfg = dict(DEFAULTS)
    cfg.update(load_config(args.config, args.overrides))
    out = args.output_dir
    os.makedirs(out, exist_ok=True)
    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg["amp"] = bool(cfg["amp"] and device.type == "cuda")
    timer = Timer()

    # ---------------- data + tokenizer (trained on train only)
    data = load_examples()
    train, val, test = data["train"], data["validation"], data["test"]
    if cfg["train_limit"]:  # random subset, for quick experiments only
        train = random.Random(cfg["seed"]).sample(train, int(cfg["train_limit"]))
    tok_path = os.path.join(out, "tokenizer.json")
    if os.path.exists(tok_path):
        tok = BPETokenizer.load(tok_path)
    else:
        corpus = [e.text for e in train] + [target_text(e.triples, cfg) for e in train]
        tok = BPETokenizer.train(corpus, cfg["vocab_size"])
        tok.save(tok_path)
    src_len = tok.raw_lengths([e.text for e in train])
    tgt_len = tok.raw_lengths([target_text(e.triples, cfg) for e in train])
    length_stats = {
        "vocab_size": tok.vocab_size,
        "src_len_p50_p95_p99_max": [float(np.percentile(src_len, q)) for q in (50, 95, 99)] + [max(src_len)],
        "tgt_len_p50_p95_p99_max": [float(np.percentile(tgt_len, q)) for q in (50, 95, 99)] + [max(tgt_len)],
        "src_truncated_frac": float(np.mean([l + 1 > cfg["max_src_len"] for l in src_len])),
        "tgt_truncated_frac": float(np.mean([l + 2 > cfg["max_tgt_len"] + 1 for l in tgt_len])),
    }
    print("length stats:", length_stats)

    train_b = Batcher(train, tok, cfg, train=True)
    val_b = Batcher(val, tok, cfg, train=False)
    cfg["_total_steps"] = len(train_b) * cfg["epochs"]

    # ---------------- model / optim
    model = build_model(cfg, tok.vocab_size, tok.pad_id).to(device)
    n_params = count_parameters(model)
    print(f"parameters: {n_params}")
    save_json({"train_config": cfg, "model_config": model.cfg.to_dict()}, os.path.join(out, "config.json"))
    opt = torch.optim.Adam(model.parameters(), lr=1.0, betas=tuple(cfg["adam_betas"]), eps=cfg["adam_eps"],
                           weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=cfg["amp"])

    history: Dict = {"steps": [], "epochs": []}
    start_epoch, step, best_f1, bad_evals = 1, 0, -1.0, 0
    last_path, best_path = os.path.join(out, "last.pt"), os.path.join(out, "best.pt")
    if cfg["resume"] and os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        start_epoch, step, best_f1, bad_evals, history = (ck["epoch"] + 1, ck["step"], ck["best_f1"],
                                                          ck["bad_evals"], ck["history"])
        train_b.rng.setstate(ck["rng"])
        print(f"resumed from epoch {ck['epoch']}")

    train_time = sum(e.get("epoch_time", 0) for e in history["epochs"])
    for epoch in range(start_epoch, cfg["epochs"] + 1):
        model.train()
        t0, run_loss, run_tok, ep_loss, ep_tok = time.time(), 0.0, 0, 0.0, 0
        for src, tgt, _ in train_b:
            step += 1
            lr = lr_at(step, cfg)
            for g in opt.param_groups:
                g["lr"] = lr
            src, tgt = src.to(device, non_blocking=True), tgt.to(device, non_blocking=True)
            tgt_in, tgt_out = tgt[:, :-1], tgt[:, 1:]           # teacher forcing (shift right)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=cfg["amp"]):
                logits = model(src, tgt_in)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), tgt_out.reshape(-1),
                                   ignore_index=tok.pad_id, label_smoothing=cfg["label_smoothing"])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            scaler.step(opt)
            scaler.update()
            ntok = (tgt_out != tok.pad_id).sum().item()
            run_loss += loss.item() * ntok; run_tok += ntok
            ep_loss += loss.item() * ntok; ep_tok += ntok
            if step % cfg["log_every"] == 0:
                history["steps"].append({"step": step, "epoch": epoch, "lr": lr, "train_loss": run_loss / run_tok})
                print(f"ep {epoch} step {step} lr {lr:.2e} loss {run_loss / run_tok:.4f}", flush=True)
                run_loss, run_tok = 0.0, 0
        epoch_time = time.time() - t0
        train_time += epoch_time

        rec = {"epoch": epoch, "step": step, "train_loss": ep_loss / max(1, ep_tok),
               "val_loss": eval_loss(model, val_b, device, tok.pad_id, cfg["amp"]), "epoch_time": epoch_time}
        if epoch % cfg["eval_every"] == 0 or epoch == cfg["epochs"]:
            vex = val[: cfg["val_decode_limit"]] if cfg["val_decode_limit"] else val
            preds = decode_split(model, vex, tok, cfg, device, "greedy")
            m = evaluate(preds, ex_dicts(vex))["overall"]
            rec.update({"val_micro_f1": m["micro_f1"], "val_exact": m["exact_set_acc"],
                        "val_unparsable": m["unparsable_rate"]})
            if m["micro_f1"] > best_f1:
                best_f1, bad_evals = m["micro_f1"], 0
                torch.save({"model": model.state_dict(), "epoch": epoch, "val_micro_f1": best_f1}, best_path)
                rec["saved_best"] = True
            else:
                bad_evals += 1
        history["epochs"].append(rec)
        print(json.dumps(rec), flush=True)
        save_json(history, os.path.join(out, "history.json"))
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch, "step": step, "best_f1": best_f1, "bad_evals": bad_evals,
                    "history": history, "rng": train_b.rng.getstate()}, last_path)
        if bad_evals >= cfg["patience"]:
            print(f"early stopping at epoch {epoch}")
            break

    # ---------------- final evaluation with the best checkpoint
    ck = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    results = {}
    for split, exs in (("validation", val), ("test", test)):
        for method in cfg["test_decodings"]:
            if split == "validation" and method != "greedy":
                continue
            t0 = time.time()
            preds = decode_split(model, exs, tok, cfg, device, method)
            dt = time.time() - t0
            metrics = evaluate(preds, ex_dicts(exs))
            metrics["decode_time_s"] = dt
            write_predictions(os.path.join(out, f"predictions_{split}_{method}.jsonl"), exs, preds)
            save_json(metrics, os.path.join(out, f"metrics_{split}_{method}.json"))
            results[f"{split}_{method}"] = metrics["overall"]
            print(f"[{split}/{method}] {format_main(metrics)}  ({dt:.0f}s)")

    run_info = {
        "model": "transformer_from_scratch", "seed": cfg["seed"], "parameters": n_params,
        "best_epoch": ck["epoch"], "best_val_micro_f1": ck["val_micro_f1"],
        "epochs_run": len(history["epochs"]), "train_time_s": train_time,
        "total_wall_time_s": timer.elapsed(), "peak_gpu_mem_gb": peak_gpu_memory_gb(),
        "max_src_len": cfg["max_src_len"], "max_tgt_len": cfg["max_tgt_len"],
        "length_stats": length_stats, "hardware": hardware_info(), "results": results,
    }
    save_json(run_info, os.path.join(out, "run_info.json"))
    print("done.", json.dumps({k: v["micro_f1"] for k, v in results.items()}))


if __name__ == "__main__":
    main()
