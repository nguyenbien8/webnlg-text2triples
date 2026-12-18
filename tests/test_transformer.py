import torch
import torch.nn.functional as F

from src.transformer.decoding import beam_search, greedy_decode
from src.transformer.model import (Seq2SeqTransformer, TransformerConfig, make_causal_mask,
                                   make_padding_mask, scaled_dot_product_attention)


def tiny(**kw):
    cfg = TransformerConfig(vocab_size=50, d_model=32, n_heads=4, n_encoder_layers=2, n_decoder_layers=2,
                            d_ff=64, dropout=0.0, attn_dropout=0.0, max_len=64, **kw)
    torch.manual_seed(0)
    return Seq2SeqTransformer(cfg)


def test_attention_matches_reference():
    q, k, v = (torch.randn(2, 4, 5, 8) for _ in range(3))
    mask = make_causal_mask(5, "cpu")
    out, _ = scaled_dot_product_attention(q, k, v, mask)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # only used to verify ours
    assert torch.allclose(out, ref, atol=1e-5)


def test_masks():
    ids = torch.tensor([[5, 6, 0]])
    assert make_padding_mask(ids, 0).tolist() == [[[[True, True, False]]]]
    assert make_causal_mask(3, "cpu")[0, 0].tolist() == [[True, False, False], [True, True, False], [True, True, True]]


def test_causal_no_future_leak():
    for variant in ({}, dict(norm_position="pre", norm_type="rmsnorm", pos_encoding="rope", ffn_type="swiglu"),
                    dict(norm_position="pre", pos_encoding="rope", copy=True)):
        m = tiny(**variant).eval()
        src = torch.randint(3, 50, (1, 7))
        tgt = torch.randint(3, 50, (1, 6))
        a = m(src, tgt)
        tgt2 = tgt.clone(); tgt2[0, 4:] = 7          # change only the future
        b = m(src, tgt2)
        assert torch.allclose(a[0, :4], b[0, :4], atol=1e-5)


def test_padding_invariance():
    m = tiny().eval()
    src = torch.randint(3, 50, (1, 6))
    tgt = torch.randint(3, 50, (1, 4))
    a = m(src, tgt)
    b = m(torch.cat([src, torch.zeros(1, 3, dtype=torch.long)], 1), tgt)  # extra source padding
    assert torch.allclose(a, b, atol=1e-5)


def test_overfit_and_decode():
    torch.manual_seed(0)
    m = tiny(norm_position="pre", pos_encoding="rope")
    src = torch.randint(3, 50, (4, 6))
    tgt = torch.cat([torch.ones(4, 1, dtype=torch.long), torch.randint(3, 50, (4, 5)),
                     torch.full((4, 1), 2)], 1)  # BOS y EOS
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    for _ in range(300):
        loss = F.cross_entropy(m(src, tgt[:, :-1]).reshape(-1, 50), tgt[:, 1:].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    assert loss.item() < 0.05
    g = greedy_decode(m, src, 1, 2, 0, 10)
    b = beam_search(m, src, 1, 2, 0, 10, beam_size=3)
    assert g[:, :6].tolist() == tgt[:, 1:].tolist()
    assert b[:, :6].tolist() == tgt[:, 1:].tolist()


def test_kv_cache_matches_full_recompute():
    for variant in ({}, dict(norm_position="pre", norm_type="rmsnorm", pos_encoding="rope", ffn_type="swiglu"),
                    dict(norm_position="pre", pos_encoding="rope", copy=True)):
        m = tiny(**variant).eval()
        torch.manual_seed(1)
        src = torch.randint(3, 50, (3, 7)); src[0, 5:] = 0  # with source padding
        for fn, kw in ((greedy_decode, {}), (beam_search, {"beam_size": 3})):
            a = fn(m, src, 1, 2, 0, 12, use_cache=True, **kw)
            b = fn(m, src, 1, 2, 0, 12, use_cache=False, **kw)
            assert a.tolist() == b.tolist()
        # step logits equal full-decoder logits
        from src.transformer.model import make_padding_mask
        smask = make_padding_mask(src, 0); mem = m.encode(src, smask)
        ys = torch.randint(3, 50, (3, 6))
        full = m.decode(ys, mem, smask, src)
        caches = [dict() for _ in m.decoder]
        for t in range(6):
            step = m.decode_step(ys[:, t:t + 1], mem, smask, caches, t, src)
            assert torch.allclose(step, full[:, t], atol=1e-4)


def test_param_count_base():
    cfg = TransformerConfig(vocab_size=16000)
    n = sum(p.numel() for p in Seq2SeqTransformer(cfg).parameters())
    assert 50e6 < n < 70e6  # ~52M with tied 16k vocab (paper: 65M with 37k vocab)


def test_copy_distribution_and_learning():
    """With copy the output is a normalised distribution, and the model learns to copy
    source tokens it never saw as targets (identity task on disjoint token ranges)."""
    torch.manual_seed(0)
    m = tiny(norm_position="pre", pos_encoding="rope", copy=True)
    src = torch.randint(3, 50, (2, 6))
    logp = m(src, torch.randint(3, 50, (2, 5)))
    assert torch.allclose(logp.exp().sum(-1), torch.ones(2, 5), atol=1e-4)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    for _ in range(400):                       # train on tokens 3..29 only
        x = torch.randint(3, 30, (16, 5))
        tgt = torch.cat([torch.ones(16, 1, dtype=torch.long), x, torch.full((16, 1), 2)], 1)
        loss = F.cross_entropy(m(x, tgt[:, :-1]).reshape(-1, 50), tgt[:, 1:].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    x = torch.randint(30, 50, (32, 5))         # tokens 30..49 never seen as targets
    out = greedy_decode(m, x, 1, 2, 0, 8)
    acc = (out[:, :5] == x).float().mean().item()
    assert acc > 0.15, acc                     # a model without copy scores exactly 0 here


def test_restore_ids():
    from src.transformer.train import restore_ids
    out = restore_ids('Alan Bean | birthPlace | Wheeler, Texas\nAlan Bean | status | "Retired"\n'
                      'X Y | height | 185.0 (centimetres)')
    assert out.split("\n") == ["Alan_Bean | birthPlace | Wheeler,_Texas", 'Alan_Bean | status | "Retired"',
                               "X_Y | height | 185.0 (centimetres)"]


def test_entity_substitution_consistent():
    import random
    from src.transformer.train import substitute_entities
    text = "Alan Bean was born in Wheeler, Texas. Alan Bean flew on Apollo 12."
    tr = ["Alan_Bean | birthPlace | Wheeler,_Texas", "Alan_Bean | mission | Apollo_12",
          'Alan_Bean | almaMater | "UT Austin, B.S. 1955"']
    new_text, new_tr = substitute_entities(text, tr, random.Random(1))
    assert "Alan Bean" not in new_text and "Apollo 12" not in new_text
    for s, _, o in new_tr:                       # every substituted entity is copyable from the text
        assert s.replace("_", " ") in new_text
    assert new_tr[2][2] == '"UT Austin, B.S. 1955"'   # literals untouched
    assert new_tr[0][0] == new_tr[1][0]               # same entity -> same pseudo-name
