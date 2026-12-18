"""Merge per-text triples into one de-duplicated Knowledge Graph.

Triples coming from many texts are canonicalised with ``normalize_triple`` and
de-duplicated; the first raw surface form seen is kept as the node/edge label.
The KG is exported as TSV, JSON and GraphML and can be compared to the gold KG
(built in the same way from the reference triples).
"""
from __future__ import annotations

import json
import os
from collections import Counter
from typing import Dict, Iterable, List, Sequence, Tuple

from .triples import Triple, normalize_element, normalize_triple, parse, split_triple


class KnowledgeGraph:
    def __init__(self):
        self.edges: Dict[Triple, Triple] = {}      # normalised -> first raw surface form
        self.support: Counter = Counter()          # how many texts produced the triple
        self.n_input_triples = 0

    def add(self, triples: Iterable[Triple]):
        for t in set(triples):
            self.n_input_triples += 1
            k = normalize_triple(t)
            self.edges.setdefault(k, tuple(e.strip() for e in t))
            self.support[k] += 1

    @classmethod
    def from_outputs(cls, outputs: Sequence[str]) -> "KnowledgeGraph":
        kg = cls()
        for o in outputs:
            kg.add(parse(o)[0])
        return kg

    @classmethod
    def from_gold(cls, triple_lists: Sequence[Sequence[str]]) -> "KnowledgeGraph":
        kg = cls()
        for ts in triple_lists:
            kg.add(split_triple(t) for t in ts)
        return kg

    # -------------------------------------------------------------- stats
    def stats(self) -> Dict:
        ents = {k[0] for k in self.edges} | {k[2] for k in self.edges}
        rels = {k[1] for k in self.edges}
        return {"n_input_triples": self.n_input_triples, "n_unique_triples": len(self.edges),
                "n_entities": len(ents), "n_relations": len(rels),
                "dedup_ratio": 1 - len(self.edges) / self.n_input_triples if self.n_input_triples else 0.0}

    def compare(self, gold: "KnowledgeGraph") -> Dict[str, float]:
        P, G = set(self.edges), set(gold.edges)
        tp = len(P & G)
        p = tp / len(P) if P else 0.0
        r = tp / len(G) if G else 0.0
        return {"kg_precision": p, "kg_recall": r, "kg_f1": 2 * p * r / (p + r) if p + r else 0.0}

    # -------------------------------------------------------------- export
    def to_networkx(self):
        import networkx as nx

        g = nx.MultiDiGraph()
        for k, (s, p, o) in self.edges.items():
            g.add_node(k[0], label=s.replace("_", " "))
            g.add_node(k[2], label=o.replace("_", " ").strip('"'))
            g.add_edge(k[0], k[2], key=k[1], label=p, support=self.support[k])
        return g

    def save(self, out_dir: str, name: str = "kg"):
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, f"{name}.tsv"), "w", encoding="utf-8") as f:
            f.write("subject\tpredicate\tobject\tsupport\n")
            for k, (s, p, o) in sorted(self.edges.items()):
                f.write(f"{s}\t{p}\t{o}\t{self.support[k]}\n")
        with open(os.path.join(out_dir, f"{name}.json"), "w", encoding="utf-8") as f:
            json.dump({"stats": self.stats(),
                       "triples": [{"subject": s, "predicate": p, "object": o, "support": self.support[k]}
                                   for k, (s, p, o) in sorted(self.edges.items())]},
                      f, ensure_ascii=False, indent=1)
        try:
            import networkx as nx

            nx.write_graphml(self.to_networkx(), os.path.join(out_dir, f"{name}.graphml"))
        except Exception as e:  # networkx optional
            print("GraphML export skipped:", e)

    def draw_ego(self, path: str, center: str | None = None, radius: int = 1, max_nodes: int = 30):
        """Draw the neighbourhood of ``center`` (default: highest-degree node)."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import networkx as nx

        g = self.to_networkx()
        if g.number_of_nodes() == 0:
            print("empty KG: nothing to draw")
            return None
        if center is None:
            center = max(g.degree, key=lambda kv: kv[1])[0]
        else:
            center = normalize_element(center)
        sub = nx.ego_graph(g.to_undirected(as_view=True), center, radius=radius)
        nodes = list(sub.nodes)[:max_nodes]
        h = g.subgraph(nodes)
        pos = nx.spring_layout(h, seed=0, k=1.2)
        plt.figure(figsize=(9, 7))
        nx.draw_networkx_nodes(h, pos, node_size=[900 if n == center else 350 for n in h.nodes],
                               node_color=["#d95f02" if n == center else "#7ab8e0" for n in h.nodes])
        nx.draw_networkx_labels(h, pos, labels={n: h.nodes[n]["label"][:28] for n in h.nodes}, font_size=7)
        nx.draw_networkx_edges(h, pos, arrows=True, arrowsize=10, edge_color="#777777",
                               connectionstyle="arc3,rad=0.08")
        el = {(u, v): d["label"] for u, v, d in h.edges(data=True)}
        nx.draw_networkx_edge_labels(h, pos, edge_labels=el, font_size=6)
        plt.axis("off")
        plt.tight_layout()
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        plt.savefig(path, dpi=200)
        plt.close()
        return center
