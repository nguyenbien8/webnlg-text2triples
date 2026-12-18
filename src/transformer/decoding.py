"""Autoregressive decoding for the from-scratch Transformer: greedy and beam search.

Both use incremental decoding with a per-layer key/value cache: at step t only
the new token is fed to the decoder, self-attention keys/values of earlier
positions are reused, and the encoder keys/values for cross-attention are
projected once. ``use_cache=False`` recomputes the whole prefix at every step
(reference implementation, used by the unit tests to check equivalence).
"""
from __future__ import annotations

import torch

from .model import Seq2SeqTransformer, make_padding_mask


def _next_logits(model, ys, memory, src_mask, caches, use_cache, src):
    if use_cache:
        return model.decode_step(ys[:, -1:], memory, src_mask, caches, ys.size(1) - 1, src).float()
    return model.decode(ys, memory, src_mask, src)[:, -1].float()


@torch.no_grad()
def greedy_decode(model: Seq2SeqTransformer, src: torch.Tensor, bos: int, eos: int, pad: int,
                  max_len: int, use_cache: bool = True) -> torch.Tensor:
    """y_t = argmax_v p(v | y_<t, x). Returns (B, <=max_len) without BOS."""
    model.eval()
    src_mask = make_padding_mask(src, pad)
    memory = model.encode(src, src_mask)
    B = src.size(0)
    ys = torch.full((B, 1), bos, dtype=torch.long, device=src.device)
    done = torch.zeros(B, dtype=torch.bool, device=src.device)
    caches = [dict() for _ in model.decoder]
    for _ in range(max_len):
        logits = _next_logits(model, ys, memory, src_mask, caches, use_cache, src)
        logits[:, pad] = float("-inf")
        logits[:, bos] = float("-inf")
        nxt = logits.argmax(-1)
        nxt = torch.where(done, torch.full_like(nxt, pad), nxt)
        ys = torch.cat([ys, nxt[:, None]], dim=1)
        done |= nxt == eos
        if done.all():
            break
    return ys[:, 1:]


@torch.no_grad()
def beam_search(model: Seq2SeqTransformer, src: torch.Tensor, bos: int, eos: int, pad: int,
                max_len: int, beam_size: int = 4, length_penalty: float = 0.6,
                use_cache: bool = True) -> torch.Tensor:
    """Batched beam search with GNMT length penalty lp(Y) = ((5 + |Y|) / 6)^alpha."""
    model.eval()
    B, K = src.size(0), beam_size
    src_mask = make_padding_mask(src, pad)
    memory = model.encode(src, src_mask)
    memory = memory.repeat_interleave(K, dim=0)
    src_mask = src_mask.repeat_interleave(K, dim=0)
    src_k = src.repeat_interleave(K, dim=0)

    ys = torch.full((B * K, 1), bos, dtype=torch.long, device=src.device)
    scores = torch.zeros(B, K, device=src.device)
    scores[:, 1:] = float("-inf")  # all beams start identical: keep only one
    finished = torch.zeros(B * K, dtype=torch.bool, device=src.device)
    caches = [dict() for _ in model.decoder]

    for _ in range(max_len):
        logp = torch.log_softmax(_next_logits(model, ys, memory, src_mask, caches, use_cache, src_k), dim=-1)
        V = logp.size(-1)
        logp[:, pad] = float("-inf")
        logp[:, bos] = float("-inf")
        # a finished hypothesis can only be extended with PAD at zero cost
        logp[finished] = float("-inf")
        logp[finished, pad] = 0.0
        cand = (scores.view(-1, 1) + logp).view(B, K * V)
        top_scores, top_idx = cand.topk(K, dim=-1)
        beam_idx, tok = top_idx // V, top_idx % V
        sel = (torch.arange(B, device=src.device)[:, None] * K + beam_idx).view(-1)
        ys = torch.cat([ys[sel], tok.view(-1, 1)], dim=1)
        finished = finished[sel] | (tok.view(-1) == eos)
        scores = top_scores
        if use_cache:  # follow the surviving hypotheses (cross-attn K/V are identical within a beam)
            for c in caches:
                c["k"], c["v"] = c["k"][sel], c["v"][sel]
        if finished.all():
            break

    lengths = (ys[:, 1:] != pad).sum(1).float()
    lp = ((5.0 + lengths) / 6.0) ** length_penalty
    final = (scores.view(-1) / lp).view(B, K)
    best = final.argmax(-1)
    return ys.view(B, K, -1)[torch.arange(B, device=src.device), best, 1:]
