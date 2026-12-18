"""Merge the triples predicted for all test texts into one de-duplicated KG.

    python scripts/build_kg.py results/qwen_sft/predictions_test_greedy.jsonl --out results/qwen_sft/kg \
        [--figure report/figures/kg_qwen_sft.png] [--center Alan_Bean]

Writes kg.tsv / kg.json / kg.graphml, gold_kg.*, kg_stats.json (size, dedup
ratio, KG-level P/R/F1 against the gold KG) and an ego-graph drawing.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import read_jsonl  # noqa: E402
from src.kg import KnowledgeGraph  # noqa: E402
from src.utils import save_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("predictions")
    ap.add_argument("--out", required=True)
    ap.add_argument("--figure")
    ap.add_argument("--center")
    a = ap.parse_args()
    rows = read_jsonl(a.predictions)
    kg = KnowledgeGraph.from_outputs([r["prediction"] for r in rows])
    gold = KnowledgeGraph.from_gold([r["gold"] for r in rows])
    kg.save(a.out, "kg")
    gold.save(a.out, "gold_kg")
    stats = {"predicted": kg.stats(), "gold": gold.stats(), **kg.compare(gold)}
    if a.figure:
        stats["figure_center"] = kg.draw_ego(a.figure, a.center)
    save_json(stats, os.path.join(a.out, "kg_stats.json"))
    print(stats)


if __name__ == "__main__":
    main()
