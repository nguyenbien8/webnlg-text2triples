"""Prompt template and tokenisation for supervised fine-tuning of a chat LLM.

Each example becomes a 3-turn chat (system / user / assistant). The assistant
turn is the linearised triple set (one ``subject | predicate | object`` per
line) followed by the end-of-turn token. Only the assistant tokens contribute
to the loss: prompt tokens get the label -100.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

SYSTEM_PROMPT = "You are an information extraction system that converts English text into knowledge-graph triples."

USER_TEMPLATE = (
    "Extract every fact stated in the text as a knowledge-graph triple.\n"
    "Rules:\n"
    "- Write exactly one triple per line in the format: subject | predicate | object\n"
    "- Use DBpedia-style names: entities with underscores instead of spaces (e.g. Alan_Bean), "
    "camelCase predicates (e.g. birthPlace), literal values in double quotes when needed.\n"
    "- Output only the triples, nothing else.\n\n"
    "Text: {text}"
)

IGNORE_INDEX = -100


def build_messages(text: str, answer: Optional[str] = None,
                   shots: Sequence[Dict[str, str]] = ()) -> List[Dict[str, str]]:
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for s in shots:  # optional in-context examples (few-shot baseline)
        msgs.append({"role": "user", "content": USER_TEMPLATE.format(text=s["text"])})
        msgs.append({"role": "assistant", "content": s["answer"]})
    msgs.append({"role": "user", "content": USER_TEMPLATE.format(text=text)})
    if answer is not None:
        msgs.append({"role": "assistant", "content": answer})
    return msgs


def prompt_text(tokenizer, text: str, shots: Sequence[Dict[str, str]] = ()) -> str:
    return tokenizer.apply_chat_template(build_messages(text, shots=shots), tokenize=False,
                                         add_generation_prompt=True)


def encode_sft(tokenizer, text: str, answer: str, max_len: int) -> Dict[str, List[int]]:
    """input_ids = prompt + answer + EOS;  labels = [-100]*len(prompt) + answer + EOS."""
    p_ids = tokenizer(prompt_text(tokenizer, text), add_special_tokens=False)["input_ids"]
    a_ids = tokenizer(answer + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
    ids = (p_ids + a_ids)[:max_len]
    labels = ([IGNORE_INDEX] * len(p_ids) + a_ids)[:max_len]
    return {"input_ids": ids, "labels": labels, "attention_mask": [1] * len(ids)}


class SFTCollator:
    """Right-pads a batch; padded label positions are ignored by the loss."""

    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, feats):
        import torch

        L = max(len(f["input_ids"]) for f in feats)
        out = {"input_ids": [], "labels": [], "attention_mask": []}
        for f in feats:
            n = L - len(f["input_ids"])
            out["input_ids"].append(f["input_ids"] + [self.pad_id] * n)
            out["labels"].append(f["labels"] + [IGNORE_INDEX] * n)
            out["attention_mask"].append(f["attention_mask"] + [0] * n)
        return {k: torch.tensor(v, dtype=torch.long) for k, v in out.items()}
