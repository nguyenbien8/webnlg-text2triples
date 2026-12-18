"""Evaluation of Text-to-Triples outputs.

Primary metric (as required by the assignment): Micro Precision / Recall / F1 at
the FULL-TRIPLE level -- subject, predicate and object must all match. Duplicate
predictions inside one text are counted once (set semantics) and the order of
triples is irrelevant.

Matching is done on normalised triples (see ``triples.normalize_element``:
underscores -> spaces, quotes removed, whitespace collapsed, lower-cased). A
"strict" variant on the raw strings is also reported.

Additional metrics: Macro P/R/F1 per text, Exact-set accuracy, unparsable-output
rate, and breakdowns by number of gold triples (1, 2, >=3), by DBpedia category
(domain), seen vs. unseen categories, and per predicate (relation).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Optional, Sequence

from .triples import Triple, normalize_element, parse, split_triple, to_set


def _prf(tp: int, n_pred: int, n_gold: int) -> Dict[str, float]:
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f}


def bucket_of(n: int) -> str:
    return "1" if n == 1 else "2" if n == 2 else ">=3"


class Scorer:
    """Accumulates per-example statistics and produces a metrics dictionary."""

    def __init__(self):
        self.rows = []

    def add(self, pred_text: str, gold_triples: Sequence[str], category: str = "",
            seen: Optional[bool] = None, text: str = ""):
        pred_list, ok = parse(pred_text)
        gold_list = [split_triple(t) for t in gold_triples]
        P, G = to_set(pred_list), to_set(gold_list)
        Ps, Gs = to_set(pred_list, strict=True), to_set(gold_list, strict=True)
        self.rows.append({
            "P": P, "G": G, "tp": len(P & G), "tp_strict": len(Ps & Gs),
            "n_pred_strict": len(Ps), "n_gold_strict": len(Gs),
            "ok": ok, "n_raw_pred": len(pred_list), "category": category, "seen": seen,
            "bucket": bucket_of(len(gold_list)), "text": text,
        })

    # ------------------------------------------------------------------ core
    @staticmethod
    def _summary(rows) -> Dict[str, float]:
        if not rows:
            return {"n": 0}
        tp = sum(r["tp"] for r in rows)
        npred = sum(len(r["P"]) for r in rows)
        ngold = sum(len(r["G"]) for r in rows)
        micro = _prf(tp, npred, ngold)
        macro = [_prf(r["tp"], len(r["P"]), len(r["G"])) for r in rows]
        out = {
            "n": len(rows),
            "micro_precision": micro["precision"],
            "micro_recall": micro["recall"],
            "micro_f1": micro["f1"],
            "macro_precision": sum(m["precision"] for m in macro) / len(rows),
            "macro_recall": sum(m["recall"] for m in macro) / len(rows),
            "macro_f1": sum(m["f1"] for m in macro) / len(rows),
            "exact_set_acc": sum(r["P"] == r["G"] for r in rows) / len(rows),
            "unparsable_rate": sum(not r["ok"] for r in rows) / len(rows),
            "n_pred": npred, "n_gold": ngold, "tp": tp,
        }
        s = _prf(sum(r["tp_strict"] for r in rows), sum(r["n_pred_strict"] for r in rows),
                 sum(r["n_gold_strict"] for r in rows))
        out["strict_micro_f1"] = s["f1"]
        out["duplicate_rate"] = (sum(r["n_raw_pred"] - len(r["P"]) for r in rows)
                                 / max(1, sum(r["n_raw_pred"] for r in rows)))
        return out

    def per_predicate(self, min_support: int = 1) -> Dict[str, Dict[str, float]]:
        tp, fp, fn = Counter(), Counter(), Counter()
        for r in self.rows:
            for t in r["P"]:
                (tp if t in r["G"] else fp)[t[1]] += 1
            for t in r["G"] - r["P"]:
                fn[t[1]] += 1
        out = {}
        for p in set(tp) | set(fp) | set(fn):
            sup = tp[p] + fn[p]
            if sup < min_support:
                continue
            d = _prf(tp[p], tp[p] + fp[p], sup)
            d.update({"support": sup, "tp": tp[p], "fp": fp[p], "fn": fn[p]})
            out[p] = d
        return dict(sorted(out.items(), key=lambda kv: -kv[1]["support"]))

    def compute(self) -> Dict:
        res = {"overall": self._summary(self.rows)}
        groups = defaultdict(list)
        for r in self.rows:
            groups[("bucket", r["bucket"])].append(r)
            if r["category"]:
                groups[("category", r["category"])].append(r)
            if r["seen"] is not None:
                groups[("seen", "seen" if r["seen"] else "unseen")].append(r)
        res["by_n_triples"] = {b: self._summary(groups[("bucket", b)]) for b in ("1", "2", ">=3")
                               if groups[("bucket", b)]}
        res["by_category"] = {k[1]: self._summary(v) for k, v in sorted(groups.items())
                              if k[0] == "category"}
        res["by_seen"] = {k[1]: self._summary(v) for k, v in sorted(groups.items()) if k[0] == "seen"}
        res["by_predicate"] = self.per_predicate()
        res["errors"] = error_analysis(self.rows)
        return res


def evaluate(preds: Sequence[str], examples: Sequence[dict]) -> Dict:
    """``examples``: dicts with keys ``triples``, ``category``, ``seen``, ``text``."""
    assert len(preds) == len(examples), (len(preds), len(examples))
    sc = Scorer()
    for p, ex in zip(preds, examples):
        sc.add(p, ex["triples"], ex.get("category", ""), ex.get("seen"), ex.get("text", ""))
    return sc.compute()


# ---------------------------------------------------------------- error typing
def _in_text(elem: str, text_norm: str) -> bool:
    """Heuristic grounding test: does (most of) the element occur in the text?"""
    if not elem:
        return False
    if elem in text_norm:
        return True
    toks = [t for t in elem.replace(",", " ").replace("(", " ").replace(")", " ").split() if len(t) > 2]
    if not toks:
        return elem in text_norm
    return sum(t in text_norm for t in toks) / len(toks) >= 0.5


def classify_errors(P: set, G: set, text: str) -> Dict[str, int]:
    """Assign every false positive / false negative to one error type.

    FP types (checked in order):
      wrong_predicate   same (subject, object) as a gold triple, other relation
      inverted          gold triple with subject and object swapped
      wrong_object      same (subject, predicate) as a gold triple
      wrong_subject     same (predicate, object) as a gold triple
      hallucination     subject or object not grounded in the input text
      spurious          well-formed, grounded, but not in the gold set
    FN types:
      near_miss         gold triple that has a 1-element-off prediction above
      missing           gold triple with no related prediction at all
    """
    c = Counter()
    fps, fns = P - G, G - P
    text_norm = normalize_element(text) if text else ""
    explained = set()
    for s, p, o in fps:
        kind = None
        for g in fns:
            gs, gp, go = g
            if (s, o) == (gs, go):
                kind = "wrong_predicate"
            elif (s, o) == (go, gs) and p == gp:
                kind = "inverted"
            elif (s, p) == (gs, gp):
                kind = "wrong_object"
            elif (p, o) == (gp, go):
                kind = "wrong_subject"
            if kind:
                explained.add(g)
                break
        if kind is None:
            if text_norm and not (_in_text(s, text_norm) and _in_text(o, text_norm)):
                kind = "hallucination"
            else:
                kind = "spurious"
        c[kind] += 1
    c["near_miss"] = len(explained)
    c["missing"] = len(fns) - len(explained)
    return c


def error_analysis(rows) -> Dict:
    total = Counter()
    over = under = 0
    for r in rows:
        total.update(classify_errors(r["P"], r["G"], r["text"]))
        over += len(r["P"]) > len(r["G"])
        under += len(r["P"]) < len(r["G"])
    n = max(1, len(rows))
    out = dict(total)
    out["n_false_positive"] = sum(total[k] for k in
                                  ("wrong_predicate", "inverted", "wrong_object", "wrong_subject",
                                   "hallucination", "spurious"))
    out["n_false_negative"] = total["near_miss"] + total["missing"]
    out["over_generation_rate"] = over / n
    out["under_generation_rate"] = under / n
    return out


def format_main(m: Dict) -> str:
    o = m["overall"] if "overall" in m else m
    return (f"P={o['micro_precision']:.4f} R={o['micro_recall']:.4f} F1={o['micro_f1']:.4f} | "
            f"macroF1={o['macro_f1']:.4f} exact={o['exact_set_acc']:.4f} "
            f"unparsable={o['unparsable_rate']:.4f}")
