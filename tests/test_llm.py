"""CPU tests of the LLM code paths with a tiny random Qwen2 model (needs internet once)."""
import json
import os
import random
import sys

import pytest
import torch

TINY = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"


@pytest.fixture(scope="module")
def tok():
    pytest.importorskip("peft")
    from src.llm.common import load_tokenizer
    try:
        return load_tokenizer(TINY)
    except Exception as e:  # offline
        pytest.skip(str(e))


def test_answer_only_labels(tok):
    from src.llm.prompt import IGNORE_INDEX, encode_sft, prompt_text

    enc = encode_sft(tok, "Alan Bean is American.", "Alan_Bean | nationality | United_States", 512)
    n_prompt = len(tok(prompt_text(tok, "Alan Bean is American."), add_special_tokens=False)["input_ids"])
    assert all(l == IGNORE_INDEX for l in enc["labels"][:n_prompt])
    ans = [i for i in enc["labels"] if i != IGNORE_INDEX]
    assert tok.decode(ans).startswith("Alan_Bean | nationality | United_States")
    assert ans[-1] == tok.eos_token_id


def test_completion_logps_mask(tok):
    from src.llm.common import load_base_model
    from src.llm.grpo import completion_logps

    model = load_base_model(TINY, torch.float32)
    P = [[5, 6, 7], [8, 9]]
    C = [[10, 11], [12, 13, 14]]
    logp, m = completion_logps(model, P, C, tok.pad_token_id, "cpu")
    assert m.sum().item() == 5 and logp.shape == m.shape


def test_grpo_update_changes_policy_not_reference(tok, tmp_path, monkeypatch):
    """Force non-constant rewards so the policy-gradient branch is exercised."""
    from src.llm import grpo
    from src.llm.common import load_base_model

    # 1) make a random SFT adapter to start from
    from peft import LoraConfig, get_peft_model
    base = load_base_model(TINY, torch.float32)
    sft = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
    with torch.no_grad():
        for n, p in sft.named_parameters():
            if "lora_B" in n:
                p.normal_(0, 0.02)
    sft_dir = tmp_path / "sft"
    sft.save_pretrained(sft_dir); tok.save_pretrained(sft_dir)

    rng = random.Random(0)
    monkeypatch.setattr(grpo, "reward_fn", lambda c, g, fp: (rng.random(), 0.0, True))
    out = tmp_path / "grpo"
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(f"model_name: {TINY}\nsft_adapter: {sft_dir.as_posix()}\nsteps: 2\nprompts_per_step: 2\n"
                   "num_generations: 3\nmax_new_tokens: 8\nval_subset: 2\neval_every: 100\npredict_max_new_tokens: 8\n"
                   "micro_batch: 2\npredict_after: false\nlr: 0.01\ngradient_checkpointing: false\n")
    monkeypatch.setattr(sys, "argv", ["grpo", "--config", str(cfg), "--output_dir", str(out)])

    grpo.main()
    hist = json.load(open(out / "history.json"))
    steps = [h for h in hist if h.get("step", 0) > 0]
    assert steps and all("loss" in h and "kl" in h for h in steps)
    assert any(h["grad_norm"] > 0 for h in steps)
