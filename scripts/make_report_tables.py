"""Turn the result files into LaTeX tables included by report/main.tex.

    python scripts/make_report_tables.py --results results --out report/tables

Missing runs are rendered as "--" so the report always compiles.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# (label, run dir, decoding tag)
SYSTEMS = [
    ("Transformer-base, greedy", "transformer_base", "greedy"),
    ("Transformer-base, beam=4", "transformer_base", "beam"),
    ("Improved Transformer, greedy", "transformer_improved", "greedy"),
    ("Improved Transformer, beam=4", "transformer_improved", "beam"),
    (r"\quad + surface targets, beam=4", "transformer_surface", "beam"),
    (r"\quad + surface + copy, beam=4", "transformer_copy", "beam"),
    (r"\quad + surface + ent.\ subst., beam=4", "transformer_surface_sub", "beam"),
    (r"\quad + surface + copy + ent.\ subst., beam=4", "transformer_copy_sub", "beam"),
    ("Qwen2.5-1.5B zero-shot", "qwen_zeroshot", "greedy"),
    ("Qwen2.5-1.5B 3-shot", "qwen_3shot", "greedy_3shot"),
    ("Qwen2.5-1.5B LoRA-SFT", "qwen_sft", "greedy"),
    ("Qwen2.5-1.5B SFT+GRPO", "qwen_grpo", "greedy"),
]
# compact set used in the breakdown tables
MAIN = [("TF-base", "transformer_base", "beam"), ("TF-impr.", "transformer_improved", "beam"),
        ("TF-copy+sub.", "transformer_copy_sub", "beam"),
        ("Qwen-SFT", "qwen_sft", "greedy"), ("Qwen-GRPO", "qwen_grpo", "greedy")]


def load(res, run, name):
    p = os.path.join(res, run, name)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def metrics(res, run, tag, split="test"):
    return load(res, run, f"metrics_{split}_{tag}.json")


def pct(x):
    return "--" if x is None else f"{100 * x:.2f}"


def esc(s: str) -> str:
    rep = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
           "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
           "'": r"\textquotesingle{}"}  # keep '' from merging into a curly quote
    return "".join(rep.get(c, c) for c in s)


def bold_best(cells, higher=True):
    vals = [float(c) if c not in ("--",) else None for c in cells]
    ok = [v for v in vals if v is not None]
    if not ok:
        return cells
    best = max(ok) if higher else min(ok)
    return [rf"\textbf{{{c}}}" if v == best else c for c, v in zip(cells, vals)]


def write(path, s):
    with open(path, "w", encoding="utf-8") as f:
        f.write(s)


# ---------------------------------------------------------------- tables
def table_main(res, out):
    cols = ["micro_precision", "micro_recall", "micro_f1", "macro_f1", "exact_set_acc", "unparsable_rate", "strict_micro_f1"]
    rows = []
    for label, run, tag in SYSTEMS:
        m = metrics(res, run, tag)
        o = m["overall"] if m else {}
        rows.append([label] + [pct(o.get(c)) for c in cols])
    for j in range(1, len(cols) + 1):
        colvals = bold_best([r[j] for r in rows], higher=cols[j - 1] != "unparsable_rate")
        for r, v in zip(rows, colvals):
            r[j] = v
    # rules separate: main Transformers | Transformer ablations (\quad rows) | LLM systems
    abl = [i for i, r in enumerate(rows) if r[0].startswith("\\quad")]
    cuts = {abl[0] - 1, abl[-1]} if abl else {3}
    body = "\n".join(" & ".join(r) + r" \\" + (r" \midrule" if i in cuts else "") for i, r in enumerate(rows))
    write(os.path.join(out, "tab_main.tex"), rf"""\begin{{table*}}[t]
\centering
\caption{{Test results on WebNLG+ 2020 (1,779 texts). Micro P/R/F1 at the full-triple level (subject, predicate and object must all match, after normalisation), macro F1 over texts, exact-set accuracy, unparsable-output rate (lower is better) and strict micro F1 on raw strings. All numbers in \%.}}
\label{{tab:main}}
\begin{{tabular}}{{lccccccc}}
\toprule
System & Micro-P & Micro-R & Micro-F1 & Macro-F1 & Exact-set & Unparsable$\downarrow$ & Strict-F1 \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table*}}
""")


def table_breakdown(res, out):
    ms = [metrics(res, run, tag) for _, run, tag in MAIN]
    head = " & ".join(l for l, _, _ in MAIN)
    lines = []
    for b, lab in (("1", "1 triple"), ("2", "2 triples"), (">=3", r"$\geq$3 triples")):
        n = next((m["by_n_triples"][b]["n"] for m in ms if m and b in m["by_n_triples"]), "--")
        cells = [pct(m["by_n_triples"][b]["micro_f1"]) if m and b in m["by_n_triples"] else "--" for m in ms]
        lines.append(f"{lab} ({n}) & " + " & ".join(bold_best(cells)) + r" \\")
    lines.append(r"\midrule")
    for s in ("seen", "unseen"):
        n = next((m["by_seen"][s]["n"] for m in ms if m and s in m["by_seen"]), "--")
        cells = [pct(m["by_seen"][s]["micro_f1"]) if m and s in m["by_seen"] else "--" for m in ms]
        lines.append(f"{s} categories ({n}) & " + " & ".join(bold_best(cells)) + r" \\")
    lines.append(r"\midrule")
    cats = sorted({c for m in ms if m for c in m["by_category"]})
    for c in cats:
        n = next((m["by_category"][c]["n"] for m in ms if m and c in m["by_category"]), "--")
        cells = [pct(m["by_category"][c]["micro_f1"]) if m and c in m["by_category"] else "--" for m in ms]
        mark = r"$^\dagger$" if c in ("Film", "MusicalWork", "Scientist") else ""
        lines.append(f"{c}{mark} ({n}) & " + " & ".join(bold_best(cells)) + r" \\")
    write(os.path.join(out, "tab_breakdown.tex"), rf"""\begin{{table}}[t]
\centering
\caption{{Test micro-F1 (\%) by number of gold triples per text, by seen/unseen category and by DBpedia category (domain); $^\dagger$ = category unseen in training. Number of texts in parentheses.}}
\label{{tab:breakdown}}
\scriptsize
\setlength{{\tabcolsep}}{{3pt}}
\begin{{adjustbox}}{{max width=\columnwidth}}
\begin{{tabular}}{{l{'c' * len(MAIN)}}}
\toprule
Subset & {head} \\
\midrule
{chr(10).join(lines)}
\bottomrule
\end{{tabular}}
\end{{adjustbox}}
\end{{table}}
""")


def table_predicates(res, out, k=15):
    ms = [metrics(res, run, tag) for _, run, tag in MAIN]
    ref = next((m for m in ms if m), None)
    if ref is None:
        preds = []
    else:
        preds = list(ref["by_predicate"].items())[:k]
    lines = []
    for p, d in preds:
        cells = [pct(m["by_predicate"].get(p, {}).get("f1")) if m else "--" for m in ms]
        lines.append(f"{esc(p)} ({d['support']}) & " + " & ".join(bold_best(cells)) + r" \\")
    if not lines:
        lines = [r"-- & -- & -- & -- & -- \\"]
    head = " & ".join(l for l, _, _ in MAIN)
    write(os.path.join(out, "tab_predicates.tex"), rf"""\begin{{table}}[t]
\centering
\caption{{Test F1 (\%) for the {k} most frequent relations (gold support in parentheses).}}
\label{{tab:predicates}}
\scriptsize
\setlength{{\tabcolsep}}{{3pt}}
\begin{{adjustbox}}{{max width=\columnwidth}}
\begin{{tabular}}{{l{'c' * len(MAIN)}}}
\toprule
Relation & {head} \\
\midrule
{chr(10).join(lines)}
\bottomrule
\end{{tabular}}
\end{{adjustbox}}
\end{{table}}
""")


def table_errors(res, out):
    ms = [metrics(res, run, tag) for _, run, tag in MAIN]
    keys = [("wrong_predicate", "FP: wrong relation"), ("wrong_subject", "FP: wrong subject"),
            ("wrong_object", "FP: wrong object"), ("inverted", "FP: inverted direction"),
            ("hallucination", "FP: hallucinated entity"), ("spurious", "FP: spurious (grounded)"),
            ("n_false_positive", r"\textit{FP total}"), ("near_miss", "FN: near miss"),
            ("missing", "FN: missing triple"), ("n_false_negative", r"\textit{FN total}")]
    lines = []
    for k, lab in keys:
        cells = [str(m["errors"].get(k, 0)) if m else "--" for m in ms]
        lines.append(f"{lab} & " + " & ".join(cells) + r" \\" + (r" \midrule" if k == "n_false_positive" else ""))
    lines.append(r"\midrule")
    for k, lab in (("over_generation_rate", r"over-generation (\%)"), ("under_generation_rate", r"under-generation (\%)")):
        lines.append(f"{lab} & " + " & ".join(pct(m["errors"].get(k)) if m else "--" for m in ms) + r" \\")
    lines.append(r"unparsable (\%) & " + " & ".join(pct(m["overall"]["unparsable_rate"]) if m else "--" for m in ms) + r" \\")
    head = " & ".join(l for l, _, _ in MAIN)
    write(os.path.join(out, "tab_errors.tex"), rf"""\begin{{table}}[t]
\centering
\caption{{Error analysis on the test set: false positives (FP) and false negatives (FN) by type (counts), over/under-generation (share of texts with more/fewer predicted than gold triples).}}
\label{{tab:errors}}
\scriptsize
\setlength{{\tabcolsep}}{{3pt}}
\begin{{adjustbox}}{{max width=\columnwidth}}
\begin{{tabular}}{{l{'c' * len(MAIN)}}}
\toprule
Error type & {head} \\
\midrule
{chr(10).join(lines)}
\bottomrule
\end{{tabular}}
\end{{adjustbox}}
\end{{table}}
""")


def fmt_params(n):
    if n is None:
        return "--"
    return f"{n / 1e9:.2f}B" if n >= 1e9 else f"{n / 1e6:.1f}M"


def table_cost(res, out):
    rows = []
    specs = [("Transformer-base", "transformer_base"), ("Improved Transformer", "transformer_improved"),
             (r"\quad + surface + copy", "transformer_copy"),
             (r"\quad + surface + copy + ent.\ subst.", "transformer_copy_sub"),
             ("Qwen2.5-1.5B LoRA-SFT", "qwen_sft"), ("+ GRPO", "qwen_grpo")]
    for label, run in specs:
        ri = load(res, run, "run_info.json") or {}
        if run.startswith("transformer_copy") and not ri:
            continue  # optional ablation not run
        p = ri.get("parameters") or {}
        gpus = (ri.get("hardware") or {}).get("gpus") or []
        gpu = f"{len(gpus)}$\\times${gpus[0]['name'].replace('Tesla ', '').replace('NVIDIA ', '')}" if gpus else "--"
        t = ri.get("train_time_s")
        mt = metrics(res, run, "beam" if run.startswith("transformer") else "greedy")
        dec = mt.get("decode_time_s") if mt else None
        ep = ri.get("best_epoch")
        rows.append(" & ".join([label, fmt_params(p.get("total")), fmt_params(p.get("trainable")), gpu,
                                f"{t / 3600:.2f}" if t else "--",
                                f"{ri['peak_gpu_mem_gb']:.1f}" if ri.get("peak_gpu_mem_gb") else "--",
                                f"{dec / 60:.1f}" if dec else "--",
                                str(ep) if ep else str(ri.get("best_step", "--"))]) + r" \\")
    write(os.path.join(out, "tab_cost.tex"), rf"""\begin{{table*}}[t]
\centering
\caption{{Model size and compute cost. Train time is wall-clock hours of the training run; decode time is minutes for the 1,779 test texts (beam=4 for Transformers, greedy for Qwen). Best epoch (Transformers) / best GRPO step selected on validation.}}
\label{{tab:cost}}
\begin{{tabular}}{{lccccccc}}
\toprule
Model & Params & Trainable & GPU & Train (h) & Peak mem (GB) & Decode (min) & Best ep./step \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table*}}
""")


def table_kg(res, out):
    rows = []
    for label, run, tag in MAIN:
        s = load(res, run, "kg/kg_stats.json")
        if not s:
            rows.append(f"{label} & -- & -- & -- & -- & -- & -- & -- \\\\")
            continue
        p = s["predicted"]
        rows.append(f"{label} & {p['n_input_triples']} & {p['n_unique_triples']} & {p['n_entities']} & "
                    f"{p['n_relations']} & {pct(s['kg_precision'])} & {pct(s['kg_recall'])} & {pct(s['kg_f1'])} \\\\")
    gold = next((load(res, run, "kg/kg_stats.json") for _, run, _ in MAIN if load(res, run, "kg/kg_stats.json")), None)
    if gold:
        g = gold["gold"]
        rows.append(rf"\midrule Gold & {g['n_input_triples']} & {g['n_unique_triples']} & {g['n_entities']} & {g['n_relations']} & -- & -- & -- \\")
    write(os.path.join(out, "tab_kg.tex"), rf"""\begin{{table}}[t]
\centering
\caption{{Knowledge graph merged from all test texts: triples before/after de-duplication, entities, relations and KG-level P/R/F1 (\%) against the gold KG.}}
\label{{tab:kg}}
\scriptsize
\setlength{{\tabcolsep}}{{2.5pt}}
\begin{{adjustbox}}{{max width=\columnwidth}}
\begin{{tabular}}{{lccccccc}}
\toprule
System & Triples & Unique & Ent. & Rel. & P & R & F1 \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{adjustbox}}
\end{{table}}
""")


def table_examples(res, out, n=3):
    from src.data import read_jsonl
    from src.triples import parse, split_triple, to_set

    files = {lab: os.path.join(res, run, f"predictions_test_{tag}.jsonl") for lab, run, tag in MAIN}
    preds = {lab: read_jsonl(f) for lab, f in files.items() if os.path.exists(f)}
    if not preds:
        write(os.path.join(out, "tab_examples.tex"), "% no predictions available yet\n")
        return
    labs = list(preds)
    base = preds[labs[0]]

    def correct(lab, i):
        r = preds[lab][i]
        return to_set(parse(r["prediction"])[0]) == to_set(split_triple(t) for t in r["gold"])

    # pick: a short seen example, a multi-triple example, an unseen-category example
    picks = []
    crit = [lambda r: r["n_triples"] == 2 and r["seen"],
            lambda r: r["n_triples"] >= 4 and r["seen"],
            lambda r: not r["seen"] and r["n_triples"] >= 2]
    for c in crit:
        cands = [i for i, r in enumerate(base) if c(r) and i not in picks and len(r["text"]) < 260]
        diff = [i for i in cands if len({correct(l, i) for l in labs}) > 1]  # systems disagree
        if (diff or cands):
            picks.append((diff or cands)[0])
    blocks = []
    for i in picks[:n]:
        r = base[i]
        # \newline (not \\) breaks lines inside a p-column cell without ending the table row
        gold = r"\newline ".join(esc(t) for t in r["gold"])
        rows = [rf"\textbf{{Text}} ({esc(r['category'])}): {esc(r['text'])} \\",
                rf"\textbf{{Gold}}: \texttt{{{gold}}} \\"]
        for l in labs:
            lines_p = [x.strip() for x in preds[l][i]["prediction"].strip().split("\n") if x.strip()]
            p = r"\newline ".join(esc(x) for x in lines_p) if lines_p else "(empty)"
            mark = r"\checkmark" if correct(l, i) else r"$\times$"
            rows.append(rf"\textbf{{{l}}} {mark}: \texttt{{{p}}} \\")
        blocks.append("\n".join(rows))
    body = "\n\\midrule\n".join(blocks)
    write(os.path.join(out, "tab_examples.tex"), rf"""\begin{{table*}}[t]
\centering
\caption{{Qualitative examples from the test set (raw model outputs, one triple per line). \checkmark{{}} = exact triple set.}}
\label{{tab:examples}}
\scriptsize
\begin{{tabular}}{{p{{0.97\textwidth}}}}
\toprule
{body}
\bottomrule
\end{{tabular}}
\end{{table*}}
""")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="report/tables")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for f in (table_main, table_breakdown, table_predicates, table_errors, table_cost, table_kg, table_examples):
        f(a.results, a.out)
    print("tables written to", a.out)


if __name__ == "__main__":
    main()
