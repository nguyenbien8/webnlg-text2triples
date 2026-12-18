"""Transformer encoder-decoder implemented from scratch.

Follows "Attention Is All You Need" (Vaswani et al., 2017). No use of
``nn.Transformer*``, ``nn.MultiheadAttention`` or ``F.scaled_dot_product_attention``:
every component (embedding, positional encoding, scaled dot-product attention,
multi-head self/cross attention, causal and padding masks, residual + layer
norm, position-wise FFN, output projection) is written explicitly below.

Baseline (``norm_position="post"``, ``norm_type="layernorm"``,
``pos_encoding="sinusoidal"``, ``ffn_type="relu"``) is the original
Transformer-base. The other options implement the improved variant:

* Pre-LN residual blocks (Xiong et al., 2020) - more stable optimisation
* RMSNorm (Zhang & Sennrich, 2019)
* Rotary position embeddings, RoPE (Su et al., 2021) - relative positions
* SwiGLU feed-forward (Shazeer, 2020), parameter-matched to d_ff
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TransformerConfig:
    vocab_size: int = 16000
    d_model: int = 512
    n_heads: int = 8
    n_encoder_layers: int = 6
    n_decoder_layers: int = 6
    d_ff: int = 2048
    dropout: float = 0.1
    attn_dropout: float = 0.1
    max_len: int = 512
    pad_id: int = 0
    norm_position: str = "post"      # "post" (original) | "pre"
    norm_type: str = "layernorm"     # "layernorm" | "rmsnorm"
    pos_encoding: str = "sinusoidal"  # "sinusoidal" | "rope"
    ffn_type: str = "relu"           # "relu" | "swiglu"
    tie_embeddings: bool = True      # share src/tgt embeddings and pre-softmax weights
    copy: bool = False               # pointer-generator copy mechanism (See et al., 2017)
    eps: float = 1e-6

    def to_dict(self):
        return asdict(self)


# ============================================================== embeddings
class TokenEmbedding(nn.Module):
    """Lookup table E in R^{V x d}; output is scaled by sqrt(d_model) (Sec. 3.4)."""

    def __init__(self, vocab_size: int, d_model: int, pad_id: int):
        super().__init__()
        self.d_model = d_model
        self.weight = nn.Parameter(torch.randn(vocab_size, d_model) * d_model ** -0.5)
        with torch.no_grad():
            self.weight[pad_id].zero_()

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.weight[ids] * math.sqrt(self.d_model)


class SinusoidalPositionalEncoding(nn.Module):
    """PE(pos, 2i) = sin(pos / 10000^{2i/d}),  PE(pos, 2i+1) = cos(pos / 10000^{2i/d})."""

    def __init__(self, d_model: int, max_len: int):
        super().__init__()
        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        return x + self.pe[offset: offset + x.size(1)].unsqueeze(0).to(x.dtype)


class RotaryEmbedding(nn.Module):
    """RoPE: rotate each (even, odd) feature pair of q and k by an angle
    proportional to the absolute position, so q_m . k_n depends only on m - n."""

    def __init__(self, head_dim: int, max_len: int, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        t = torch.arange(max_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)                       # (L, hd/2)
        emb = torch.cat([freqs, freqs], dim=-1)               # (L, hd)
        self.register_buffer("cos", emb.cos(), persistent=False)
        self.register_buffer("sin", emb.sin(), persistent=False)

    @staticmethod
    def _rotate_half(x):
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([-x2, x1], dim=-1)

    def rotate(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        """Rotate x: (B, h, T, hd) whose positions are offset .. offset+T-1."""
        T = x.size(2)
        c = self.cos[offset: offset + T].to(x.dtype)
        s = self.sin[offset: offset + T].to(x.dtype)
        return x * c + self._rotate_half(x) * s

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.rotate(q), self.rotate(k)


# ============================================================== normalisation
class LayerNorm(nn.Module):
    """y = gamma * (x - mu) / sqrt(var + eps) + beta, computed in float32."""

    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d))
        self.beta = nn.Parameter(torch.zeros(d))
        self.eps = eps

    def forward(self, x):
        x32 = x.float()
        mu = x32.mean(-1, keepdim=True)
        var = x32.var(-1, keepdim=True, unbiased=False)
        y = (x32 - mu) * torch.rsqrt(var + self.eps)
        return (self.gamma * y + self.beta).to(x.dtype)


class RMSNorm(nn.Module):
    """y = g * x / sqrt(mean(x^2) + eps)."""

    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        x32 = x.float()
        y = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (self.gamma * y).to(x.dtype)


def make_norm(cfg: TransformerConfig) -> nn.Module:
    return RMSNorm(cfg.d_model, cfg.eps) if cfg.norm_type == "rmsnorm" else LayerNorm(cfg.d_model, cfg.eps)


# ============================================================== attention
def scaled_dot_product_attention(q, k, v, mask: Optional[torch.Tensor] = None,
                                 dropout: Optional[nn.Module] = None):
    """Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k) + M) V.

    q: (B, h, Tq, dk); k, v: (B, h, Tk, dk);
    mask: bool tensor broadcastable to (B, h, Tq, Tk), True = may attend.
    """
    dk = q.size(-1)
    scores = torch.matmul(q, k.transpose(-2, -1)).float() / math.sqrt(dk)
    if mask is not None:
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
    attn = torch.softmax(scores, dim=-1).to(q.dtype)
    attn_d = dropout(attn) if dropout is not None else attn
    return torch.matmul(attn_d, v), attn  # weights returned before dropout (sum to 1)


class MultiHeadAttention(nn.Module):
    """MultiHead(Q,K,V) = Concat(head_1..head_h) W^O,
    head_i = Attention(Q W_i^Q, K W_i^K, V W_i^V)."""

    def __init__(self, d_model: int, n_heads: int, attn_dropout: float,
                 rope: Optional[RotaryEmbedding] = None):
        super().__init__()
        assert d_model % n_heads == 0
        self.h, self.dk = n_heads, d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(attn_dropout)
        self.rope = rope
        self.last_attn: Optional[torch.Tensor] = None
        self.keep_attn = False
        self.export_attn = False   # keep head-averaged weights WITH gradient (copy mechanism)
        self.copy_attn: Optional[torch.Tensor] = None

    def _split(self, x):  # (B, T, d) -> (B, h, T, dk)
        B, T, _ = x.shape
        return x.view(B, T, self.h, self.dk).transpose(1, 2)

    def forward(self, query, key, value, mask=None):
        q, k, v = self._split(self.w_q(query)), self._split(self.w_k(key)), self._split(self.w_v(value))
        if self.rope is not None:
            q, k = self.rope(q, k)
        out, attn = scaled_dot_product_attention(q, k, v, mask, self.dropout)
        if self.keep_attn:
            self.last_attn = attn.detach()
        if self.export_attn:
            self.copy_attn = attn.mean(1)  # (B, Tq, Tk)
        return self._merge(out)

    def _merge(self, out):
        B, _, T, _ = out.shape
        out = out.transpose(1, 2).contiguous().view(B, T, self.h * self.dk)  # concat heads
        return self.w_o(out)

    # ---- incremental decoding with a key/value cache (inference only) ----
    def step_self(self, x, cache: dict, t: int):
        """Masked self-attention for the new position t: q from x (B,1,d); keys and
        values of positions < t come from the cache, so no causal mask is needed."""
        q, k, v = self._split(self.w_q(x)), self._split(self.w_k(x)), self._split(self.w_v(x))
        if self.rope is not None:
            q, k = self.rope.rotate(q, t), self.rope.rotate(k, t)
        if "k" in cache:
            k = torch.cat([cache["k"], k], dim=2)
            v = torch.cat([cache["v"], v], dim=2)
        cache["k"], cache["v"] = k, v
        out, _ = scaled_dot_product_attention(q, k, v, None, None)
        return self._merge(out)

    def step_cross(self, x, memory, src_mask, cache: dict):
        """Cross-attention; projected encoder keys/values are computed once."""
        if "ck" not in cache:
            cache["ck"], cache["cv"] = self._split(self.w_k(memory)), self._split(self.w_v(memory))
        q = self._split(self.w_q(x))
        out, attn = scaled_dot_product_attention(q, cache["ck"], cache["cv"], src_mask, None)
        if self.export_attn:
            self.copy_attn = attn.mean(1)
        return self._merge(out)


# ============================================================== feed-forward
class PositionwiseFFN(nn.Module):
    """FFN(x) = max(0, x W1 + b1) W2 + b2."""

    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff)
        self.w2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w2(self.dropout(F.relu(self.w1(x))))


class SwiGLUFFN(nn.Module):
    """FFN(x) = (Swish(x W1) * x W3) W2 with hidden = 2/3 d_ff (parameter matched)."""

    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super().__init__()
        hidden = int(2 * d_ff / 3)
        hidden = 64 * ((hidden + 63) // 64)
        self.w1 = nn.Linear(d_model, hidden, bias=False)
        self.w3 = nn.Linear(d_model, hidden, bias=False)
        self.w2 = nn.Linear(hidden, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w2(self.dropout(F.silu(self.w1(x)) * self.w3(x)))


def make_ffn(cfg: TransformerConfig) -> nn.Module:
    cls = SwiGLUFFN if cfg.ffn_type == "swiglu" else PositionwiseFFN
    return cls(cfg.d_model, cfg.d_ff, cfg.dropout)


# ============================================================== residual
class SublayerConnection(nn.Module):
    """Post-LN: LN(x + Dropout(Sublayer(x)))     (original Transformer)
    Pre-LN : x + Dropout(Sublayer(LN(x)))      (improved variant)"""

    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.norm = make_norm(cfg)
        self.dropout = nn.Dropout(cfg.dropout)
        self.pre = cfg.norm_position == "pre"

    def forward(self, x, sublayer):
        if self.pre:
            return x + self.dropout(sublayer(self.norm(x)))
        return self.norm(x + self.dropout(sublayer(x)))


# ============================================================== layers
class EncoderLayer(nn.Module):
    def __init__(self, cfg: TransformerConfig, rope: Optional[RotaryEmbedding]):
        super().__init__()
        self.self_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.attn_dropout, rope)
        self.ffn = make_ffn(cfg)
        self.sub1, self.sub2 = SublayerConnection(cfg), SublayerConnection(cfg)

    def forward(self, x, src_mask):
        x = self.sub1(x, lambda y: self.self_attn(y, y, y, src_mask))
        return self.sub2(x, self.ffn)


class DecoderLayer(nn.Module):
    def __init__(self, cfg: TransformerConfig, rope: Optional[RotaryEmbedding]):
        super().__init__()
        self.self_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.attn_dropout, rope)  # masked
        self.cross_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.attn_dropout, None)  # enc-dec
        self.ffn = make_ffn(cfg)
        self.sub1, self.sub2, self.sub3 = (SublayerConnection(cfg) for _ in range(3))

    def forward(self, x, memory, src_mask, tgt_mask):
        x = self.sub1(x, lambda y: self.self_attn(y, y, y, tgt_mask))
        x = self.sub2(x, lambda y: self.cross_attn(y, memory, memory, src_mask))
        return self.sub3(x, self.ffn)

    def step(self, x, memory, src_mask, cache: dict, t: int):
        x = self.sub1(x, lambda y: self.self_attn.step_self(y, cache, t))
        x = self.sub2(x, lambda y: self.cross_attn.step_cross(y, memory, src_mask, cache))
        return self.sub3(x, self.ffn)


# ============================================================== masks
def make_padding_mask(ids: torch.Tensor, pad_id: int) -> torch.Tensor:
    """(B, T) -> (B, 1, 1, T) boolean, True on real tokens."""
    return (ids != pad_id)[:, None, None, :]


def make_causal_mask(T: int, device) -> torch.Tensor:
    """(1, 1, T, T) lower-triangular: position i may attend to j <= i."""
    return torch.tril(torch.ones(T, T, dtype=torch.bool, device=device))[None, None]


# ============================================================== model
class Seq2SeqTransformer(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.cfg = cfg
        head_dim = cfg.d_model // cfg.n_heads
        self.rope = RotaryEmbedding(head_dim, cfg.max_len) if cfg.pos_encoding == "rope" else None
        self.pos = SinusoidalPositionalEncoding(cfg.d_model, cfg.max_len) if self.rope is None else None

        self.src_embed = TokenEmbedding(cfg.vocab_size, cfg.d_model, cfg.pad_id)
        self.tgt_embed = self.src_embed if cfg.tie_embeddings else TokenEmbedding(cfg.vocab_size, cfg.d_model, cfg.pad_id)
        self.emb_dropout = nn.Dropout(cfg.dropout)

        self.encoder = nn.ModuleList(EncoderLayer(cfg, self.rope) for _ in range(cfg.n_encoder_layers))
        self.decoder = nn.ModuleList(DecoderLayer(cfg, self.rope) for _ in range(cfg.n_decoder_layers))
        pre = cfg.norm_position == "pre"
        self.enc_final_norm = make_norm(cfg) if pre else nn.Identity()
        self.dec_final_norm = make_norm(cfg) if pre else nn.Identity()

        self.out_proj = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)  # output projection
        if cfg.copy:
            # p_gen = sigmoid(w^T h_t + b): probability of generating from the vocabulary
            self.p_gen = nn.Linear(cfg.d_model, 1)
            self.decoder[-1].cross_attn.export_attn = True
        self._init_weights()
        if cfg.tie_embeddings:
            self.out_proj.weight = self.tgt_embed.weight  # weight tying (Sec. 3.4)

    def _init_weights(self):
        for name, p in self.named_parameters():
            if p.dim() > 1 and "embed" not in name:
                nn.init.xavier_uniform_(p)
            elif name.endswith(".bias"):
                nn.init.zeros_(p)

    # ------------------------------------------------------------------
    def _embed(self, emb: TokenEmbedding, ids):
        x = emb(ids)
        if self.pos is not None:
            x = self.pos(x)
        return self.emb_dropout(x)

    def encode(self, src: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        x = self._embed(self.src_embed, src)
        for layer in self.encoder:
            x = layer(x, src_mask)
        return self.enc_final_norm(x)

    def _output(self, h: torch.Tensor, src: Optional[torch.Tensor]) -> torch.Tensor:
        """Output layer. Without copy: logits = h E^T. With copy (pointer-generator):
            P(w) = p_gen * softmax(h E^T)_w + (1 - p_gen) * sum_{i: x_i = w} a_i
        where a is the (head-averaged) cross-attention of the last decoder layer; the
        log of this normalised mixture is returned, so log_softmax / cross_entropy
        applied downstream leave it unchanged."""
        logits = self.out_proj(h)
        if not self.cfg.copy:
            return logits
        assert src is not None, "copy mechanism needs the source ids"
        p_vocab = torch.softmax(logits.float(), dim=-1)
        a = self.decoder[-1].cross_attn.copy_attn.float()            # (B, T, S)
        p_gen = torch.sigmoid(self.p_gen(h).float())                 # (B, T, 1)
        B, T, S = a.shape
        p_copy = torch.zeros_like(p_vocab).scatter_add_(2, src[:, None, :].expand(B, T, S), a)
        p = p_gen * p_vocab + (1.0 - p_gen) * p_copy
        return torch.log(p.clamp_min(1e-12))

    def decode(self, tgt_in: torch.Tensor, memory: torch.Tensor, src_mask: torch.Tensor,
               src: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Returns logits (log-probs with copy) (B, T, V). Builds the causal + padding target mask."""
        tgt_mask = make_padding_mask(tgt_in, self.cfg.pad_id) & make_causal_mask(tgt_in.size(1), tgt_in.device)
        x = self._embed(self.tgt_embed, tgt_in)
        for layer in self.decoder:
            x = layer(x, memory, src_mask, tgt_mask)
        return self._output(self.dec_final_norm(x), src)

    def decode_step(self, tok: torch.Tensor, memory, src_mask, caches: list, t: int,
                    src: Optional[torch.Tensor] = None) -> torch.Tensor:
        """One incremental decoder step for token ``tok`` (B, 1) at position t.
        Returns logits (B, V). ``caches`` holds one dict per decoder layer."""
        x = self.tgt_embed(tok)
        if self.pos is not None:
            x = self.pos(x, offset=t)
        x = self.emb_dropout(x)
        for layer, cache in zip(self.decoder, caches):
            x = layer.step(x, memory, src_mask, cache, t)
        return self._output(self.dec_final_norm(x), src)[:, -1]

    def forward(self, src: torch.Tensor, tgt_in: torch.Tensor) -> torch.Tensor:
        """Teacher forcing: tgt_in = [BOS, y_1, ..., y_{n-1}] -> logits for [y_1..y_n, EOS]."""
        src_mask = make_padding_mask(src, self.cfg.pad_id)
        memory = self.encode(src, src_mask)
        return self.decode(tgt_in, memory, src_mask, src)

    def set_keep_attention(self, flag: bool):
        for m in self.modules():
            if isinstance(m, MultiHeadAttention):
                m.keep_attn = flag
