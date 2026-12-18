"""Re-score a predictions file produced by any of the systems.

    python scripts/evaluate.py results/qwen_sft/predictions_test_greedy.jsonl [--out metrics.json]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import read_jsonl  # noqa: E402
from src.metrics import evaluate, format_main  # noqa: E402
from src.utils import save_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("predictions")
    ap.add_argument("--out")
    a = ap.parse_args()
    rows = read_jsonl(a.predictions)
    m = evaluate([r["prediction"] for r in rows],
                 [{"triples": r["gold"], "category": r["category"], "seen": r["seen"], "text": r["text"]} for r in rows])
    print(format_main(m))
    for b, v in m["by_n_triples"].items():
        print(f"  #triples {b:>3}: n={v['n']:5d} microF1={v['micro_f1']:.4f} exact={v['exact_set_acc']:.4f}")
    for b, v in m["by_seen"].items():
        print(f"  {b:>6}: n={v['n']:5d} microF1={v['micro_f1']:.4f}")
    print("  errors:", json.dumps(m["errors"]))
    if a.out:
        save_json(m, a.out)


if __name__ == "__main__":
    main()
