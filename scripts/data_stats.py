"""Dataset statistics for the report (table + histogram).

    python scripts/data_stats.py --out results/data_stats.json --figure report/figures/data_ntriples.pdf
"""
import argparse
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import load_examples  # noqa: E402
from src.utils import save_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/data_stats.json")
    ap.add_argument("--figure", default="report/figures/data_ntriples.pdf")
    a = ap.parse_args()
    data = load_examples()
    stats = {}
    train_preds = set()
    for split, exs in data.items():
        preds = Counter(t.split(" | ")[1] for e in exs for t in e.triples)
        if split == "train":
            train_preds = set(preds)
        ents = {x for e in exs for t in e.triples for x in (t.split(" | ")[0], t.split(" | ")[2])}
        stats[split] = {
            "n_texts": len(exs), "n_triples": sum(e.n_triples for e in exs),
            "avg_triples": sum(e.n_triples for e in exs) / len(exs),
            "avg_words": sum(len(e.text.split()) for e in exs) / len(exs),
            "n_predicates": len(preds), "n_entities": len(ents), "n_categories": len({e.category for e in exs}),
            "unseen_category_texts": sum(not e.seen for e in exs),
            "triples_with_unseen_predicate": sum(v for k, v in preds.items() if k not in train_preds),
            "dist_n_triples": dict(sorted(Counter(e.n_triples for e in exs).items())),
        }
    save_json(stats, a.out)
    print(stats)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.2, 2.4))
    w = 0.27
    for i, (s, c) in enumerate(zip(("train", "validation", "test"), ("#4C72B0", "#55A868", "#C44E52"))):
        d = stats[s]["dist_n_triples"]
        xs = sorted(d)
        tot = sum(d.values())
        ax.bar([x + (i - 1) * w for x in xs], [100 * d[x] / tot for x in xs], width=w, label=s, color=c)
    ax.set_xlabel("triples per text"); ax.set_ylabel("% of texts"); ax.legend(fontsize=7, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.figure), exist_ok=True)
    fig.savefig(a.figure)


if __name__ == "__main__":
    main()
