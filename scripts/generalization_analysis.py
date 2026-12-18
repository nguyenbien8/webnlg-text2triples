"""Memorisation vs. generalisation analysis (relative to the TRAINING split).

For each system's test predictions it reports
  * recall on gold triples that occur verbatim in train ("seen") vs. novel ones,
  * micro-F1 on texts whose entities all occur in train vs. texts with a new entity,
  * the share of predicted triples (and of wrong predicted triples) copied verbatim
    from the training set -- a direct measure of memory-driven hallucination,
and the overlap statistics of validation/test with train.

    python scripts/generalization_analysis.py --results results --out results/generalization.json \
        --table report/tables/tab_generalization.tex
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import load_examples, read_jsonl  # noqa: E402
from src.triples import normalize_triple, parse, split_triple, to_set  # noqa: E402
from src.utils import save_json  # noqa: E402

SYSTEMS = [("Transformer-base (beam)", "transformer_base", "beam"),
           ("Improved Transformer (beam)", "transformer_improved", "beam"),
           (r"\quad + surface targets", "transformer_surface", "beam"),
           (r"\quad + surface + copy", "transformer_copy", "beam"),
           (r"\quad + surface + ent.\ subst.", "transformer_surface_sub", "beam"),
           (r"\quad + surface + copy + ent.\ subst.", "transformer_copy_sub", "beam"),
           ("Qwen zero-shot", "qwen_zeroshot", "greedy"),
           ("Qwen LoRA-SFT", "qwen_sft", "greedy"),
           ("Qwen SFT+GRPO", "qwen_grpo", "greedy")]


def prf(tp, n_pred, n_gold):
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/generalization.json")
    ap.add_argument("--table", default="report/tables/tab_generalization.tex")
    a = ap.parse_args()

    data = load_examples()
    train_tr = {normalize_triple(split_triple(t)) for e in data["train"] for t in e.triples}
    train_ent = {x for t in train_tr for x in (t[0], t[2])}

    overlap = {}
    for s in ("validation", "test"):
        ex = data[s]
        T = [normalize_triple(split_triple(t)) for e in ex for t in e.triples]
        overlap[s] = {
            "triples_seen_in_train": sum(t in train_tr for t in T) / len(T),
            "entity_mentions_seen": sum(x in train_ent for t in T for x in (t[0], t[2])) / (2 * len(T)),
            "texts_all_entities_seen": sum(all(x in train_ent for t in e.triples
                                               for x in (normalize_triple(split_triple(t))[0],
                                                         normalize_triple(split_triple(t))[2]))
                                           for e in ex) / len(ex),
        }

    res = {"overlap": overlap, "systems": {}}
    for label, run, tag in SYSTEMS:
        path = os.path.join(a.results, run, f"predictions_test_{tag}.jsonl")
        if not os.path.exists(path):
            continue
        rows = read_jsonl(path)
        g_seen = g_novel = tp_seen = tp_novel = 0
        n_pred = n_pred_mem = n_fp = n_fp_mem = 0
        known = {"tp": 0, "np": 0, "ng": 0}
        unknown = {"tp": 0, "np": 0, "ng": 0}
        for r in rows:
            P = to_set(parse(r["prediction"])[0])
            G = to_set(split_triple(t) for t in r["gold"])
            for t in G:
                if t in train_tr:
                    g_seen += 1; tp_seen += t in P
                else:
                    g_novel += 1; tp_novel += t in P
            for t in P:
                n_pred += 1; n_pred_mem += t in train_tr
                if t not in G:
                    n_fp += 1; n_fp_mem += t in train_tr
            all_known = all(x in train_ent for t in G for x in (t[0], t[2]))
            b = known if all_known else unknown
            b["tp"] += len(P & G); b["np"] += len(P); b["ng"] += len(G)
        res["systems"][run] = {
            "label": label,
            "recall_seen_triples": tp_seen / max(1, g_seen), "n_gold_seen": g_seen,
            "recall_novel_triples": tp_novel / max(1, g_novel), "n_gold_novel": g_novel,
            "f1_texts_known_entities": prf(known["tp"], known["np"], known["ng"])[2],
            "f1_texts_new_entities": prf(unknown["tp"], unknown["np"], unknown["ng"])[2],
            "pred_copied_from_train": n_pred_mem / max(1, n_pred),
            "fp_copied_from_train": n_fp_mem / max(1, n_fp),
        }
    save_json(res, a.out)
    print(json.dumps(res, indent=1))

    pct = lambda x: f"{100 * x:.1f}"
    lines = [" & ".join([v["label"], pct(v["recall_seen_triples"]), pct(v["recall_novel_triples"]),
                         pct(v["f1_texts_known_entities"]), pct(v["f1_texts_new_entities"]),
                         pct(v["fp_copied_from_train"])]) + r" \\" for v in res["systems"].values()]
    o = overlap
    os.makedirs(os.path.dirname(a.table), exist_ok=True)
    with open(a.table, "w", encoding="utf-8") as f:
        f.write(rf"""\begin{{table}}[t]
\centering
\caption{{Memorisation vs.\ generalisation on the test set (\%). Recall on gold triples that occur verbatim in the training set (seen) vs.\ novel ones; micro-F1 on texts whose entities all occur in train vs.\ texts with at least one new entity; share of false-positive triples that are copied verbatim from the training set. For reference, {pct(o['validation']['triples_seen_in_train'])}\% of validation triples but only {pct(o['test']['triples_seen_in_train'])}\% of test triples occur in train.}}
\label{{tab:generalization}}
\scriptsize
\setlength{{\tabcolsep}}{{2.5pt}}
\begin{{tabular}}{{lccccc}}
\toprule
 & \multicolumn{{2}}{{c}}{{Recall}} & \multicolumn{{2}}{{c}}{{F1 by entities}} & FP copied \\
System & seen & novel & known & new & from train \\
\midrule
{chr(10).join(lines)}
\bottomrule
\end{{tabular}}
\end{{table}}
""")


if __name__ == "__main__":
    main()
