"""Loading WebNLG+ 2020 (GEM/web_nlg, English) for the Text-to-Triples direction.

GEM/web_nlg is a data-to-text dataset: ``input`` holds the triple set and
``target``/``references`` the verbalisations. For Text-to-Triples we simply
swap the roles: the text is the input and the triple set is the target.

* train: one example per (triple set, lexicalisation) row  -> 35,426 pairs
* validation / test: by default one example per triple set using ``target``
  (the first reference); ``all_refs=True`` expands every reference.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

from .triples import split_triple

HF_NAME = "GEM/web_nlg"
SPLITS = ("train", "validation", "test")

# The 16 DBpedia categories present in train; the test set adds 3 unseen ones
# (Film, MusicalWork, Scientist).
SEEN_CATEGORIES = {
    "Airport", "Artist", "Astronaut", "Athlete", "Building", "CelestialBody",
    "City", "ComicsCharacter", "Company", "Food", "MeanOfTransportation",
    "Monument", "Politician", "SportsTeam", "University", "WrittenWork",
}


@dataclass
class Example:
    id: str
    text: str
    triples: List[str]          # raw dataset strings "s | p | o"
    category: str
    n_triples: int
    seen: bool
    meta: Dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


def load_raw(cache_dir: Optional[str] = None):
    """Load the English config of GEM/web_nlg.

    The original repository ships a loading script which recent versions of
    ``datasets`` refuse to execute, so we fall back to the auto-converted
    parquet files published on the Hub (identical content).
    """
    from datasets import load_dataset

    try:
        return load_dataset(HF_NAME, "en", cache_dir=cache_dir)
    except Exception:  # script not supported -> parquet mirror
        files = {s: f"hf://datasets/{HF_NAME}@refs/convert/parquet/en/{s}/*.parquet"
                 for s in SPLITS}
        return load_dataset("parquet", data_files=files, cache_dir=cache_dir)


def build_examples(raw_split, split: str, all_refs: bool = False,
                   limit: Optional[int] = None) -> List[Example]:
    out: List[Example] = []
    for row in raw_split:
        triples = [" | ".join(split_triple(t)) for t in row["input"]]
        texts = [row["target"]]
        if all_refs and split != "train" and row.get("references"):
            texts = list(dict.fromkeys(row["references"]))  # unique, keep order
        for j, text in enumerate(texts):
            out.append(Example(
                id=row["gem_id"] if len(texts) == 1 else f"{row['gem_id']}#ref{j}",
                text=text.strip(),
                triples=triples,
                category=row["category"],
                n_triples=len(triples),
                seen=row["category"] in SEEN_CATEGORIES,
                meta={"webnlg_id": row.get("webnlg_id", "")},
            ))
        if limit and len(out) >= limit:
            break
    return out[:limit] if limit else out


def load_examples(splits=SPLITS, all_refs: bool = False, limits: Optional[Dict[str, int]] = None,
                  cache_dir: Optional[str] = None) -> Dict[str, List[Example]]:
    raw = load_raw(cache_dir)
    limits = limits or {}
    return {s: build_examples(raw[s], s, all_refs=all_refs, limit=limits.get(s)) for s in splits}


def save_jsonl(rows, path: str):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r.to_dict() if hasattr(r, "to_dict") else r, ensure_ascii=False) + "\n")


def read_jsonl(path: str) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]
