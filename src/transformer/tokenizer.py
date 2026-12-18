"""Byte-level BPE tokenizer trained ONLY on the training split.

A single vocabulary is shared by source texts and target triple strings so that
entity names can be copied token-by-token and embeddings can be tied.
"""
from __future__ import annotations

import os
from typing import Iterable, List

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

PAD, BOS, EOS, UNK = "<pad>", "<s>", "</s>", "<unk>"
SPECIALS = [PAD, BOS, EOS, UNK]


class BPETokenizer:
    def __init__(self, tok: Tokenizer):
        self.tok = tok
        self.pad_id = tok.token_to_id(PAD)
        self.bos_id = tok.token_to_id(BOS)
        self.eos_id = tok.token_to_id(EOS)
        assert (self.pad_id, self.bos_id, self.eos_id) == (0, 1, 2)

    @property
    def vocab_size(self) -> int:
        return self.tok.get_vocab_size()

    @classmethod
    def train(cls, corpus: Iterable[str], vocab_size: int = 16000, min_frequency: int = 2) -> "BPETokenizer":
        tok = Tokenizer(models.BPE(unk_token=UNK))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=min_frequency,
                                      special_tokens=SPECIALS,
                                      initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                      show_progress=False)
        tok.train_from_iterator(corpus, trainer)
        return cls(tok)

    def save(self, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.tok.save(path)

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        return cls(Tokenizer.from_file(path))

    def encode_batch(self, texts: List[str], max_len: int, add_bos: bool = False) -> List[List[int]]:
        """Encode, append EOS (and optionally prepend BOS), truncate to max_len."""
        out = []
        for enc in self.tok.encode_batch(texts, add_special_tokens=False):
            ids = enc.ids[: max_len - 1 - int(add_bos)] + [self.eos_id]
            out.append(([self.bos_id] if add_bos else []) + ids)
        return out

    def raw_lengths(self, texts: List[str]) -> List[int]:
        return [len(e.ids) for e in self.tok.encode_batch(texts, add_special_tokens=False)]

    def decode(self, ids: List[int]) -> str:
        if self.eos_id in ids:
            ids = ids[: ids.index(self.eos_id)]
        ids = [i for i in ids if i not in (self.pad_id, self.bos_id)]
        return self.tok.decode(ids, skip_special_tokens=True)
