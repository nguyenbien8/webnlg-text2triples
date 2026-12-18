"""Triple linearization, parsing and normalization.

A triple set is linearized as one triple per line::

    Alan_Bean | nationality | United_States
    Alan_Bean | occupation | Test_pilot

The same textual format is used as the decoder target of the from-scratch
Transformer and as the assistant answer of the fine-tuned LLM, so both systems
are parsed and scored by exactly the same code.
"""
from __future__ import annotations

import random
import re
from typing import Iterable, List, Sequence, Tuple

Triple = Tuple[str, str, str]

SEP = " | "
_WS = re.compile(r"\s+")


def split_triple(t: str) -> Triple:
    """Split a dataset triple string ``"s | p | o"`` into a tuple."""
    parts = [p.strip() for p in t.split("|")]
    if len(parts) != 3:
        raise ValueError(f"Malformed triple: {t!r}")
    return parts[0], parts[1], parts[2]


def linearize(triples: Sequence[str] | Sequence[Triple], shuffle: bool = False,
              rng: random.Random | None = None) -> str:
    """Turn a list of triples into the target string (one triple per line).

    ``shuffle=True`` randomly permutes the triple order. Because the evaluation is
    order-invariant, this is a label-preserving data augmentation.
    """
    items = [split_triple(t) if isinstance(t, str) else tuple(t) for t in triples]
    if shuffle:
        items = list(items)
        (rng or random).shuffle(items)
    return "\n".join(SEP.join(x) for x in items)


def parse(text: str) -> Tuple[List[Triple], bool]:
    """Parse a generated string into triples.

    Returns ``(triples, ok)``. Every non-empty line must contain exactly three
    non-empty fields separated by ``|``. Malformed lines are dropped (the valid
    lines still count as predictions) and the output is flagged ``ok=False``.
    An output with no valid triple at all is also flagged as unparsable.
    """
    triples: List[Triple] = []
    ok = True
    for line in text.replace("\r", "").split("\n"):
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) == 3 and all(parts):
            triples.append((parts[0], parts[1], parts[2]))
        else:
            ok = False
    if not triples:
        ok = False
    return triples, ok


def normalize_element(x: str) -> str:
    """Canonical form used for matching: underscores -> spaces, drop double
    quotes, collapse whitespace, lower-case."""
    x = x.replace("_", " ").replace('"', " ")
    return _WS.sub(" ", x).strip().lower()


def normalize_triple(t: Triple) -> Triple:
    return tuple(normalize_element(e) for e in t)  # type: ignore[return-value]


def strict_triple(t: Triple) -> Triple:
    """Strict form: only surrounding whitespace is removed."""
    return tuple(_WS.sub(" ", e).strip() for e in t)  # type: ignore[return-value]


def to_set(triples: Iterable[Triple], strict: bool = False) -> set:
    f = strict_triple if strict else normalize_triple
    return {f(t) for t in triples}
