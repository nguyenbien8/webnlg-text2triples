from src.kg import KnowledgeGraph
from src.metrics import classify_errors, evaluate
from src.triples import linearize, normalize_triple, parse


def ex(triples, text="", cat="Airport", seen=True):
    return {"triples": triples, "text": text, "category": cat, "seen": seen}


def test_parse_and_linearize_roundtrip():
    gold = ['Alan_Bean | nationality | United_States', 'Alan_Bean | status | "Retired"']
    t, ok = parse(linearize(gold))
    assert ok and t == [("Alan_Bean", "nationality", "United_States"), ("Alan_Bean", "status", '"Retired"')]
    t, ok = parse("a | b | c\nbroken line")
    assert not ok and t == [("a", "b", "c")]
    assert parse("")[1] is False


def test_normalization():
    assert normalize_triple(("Alan_Bean", "status", '"Retired"')) == ("alan bean", "status", "retired")


def test_micro_dedup_order_invariance():
    gold = ["A | p | B", "A | q | C"]
    m = evaluate(["A | q | C\nA | p | B\nA | p | B"], [ex(gold)])["overall"]
    assert m["micro_f1"] == 1.0 and m["exact_set_acc"] == 1.0 and m["duplicate_rate"] > 0


def test_micro_vs_macro():
    golds = [["A | p | B"], ["C | p | D", "C | q | E", "C | r | F"]]
    preds = ["A | p | B", "C | p | D\nC | x | E"]
    m = evaluate(preds, [ex(golds[0]), ex(golds[1])])
    o = m["overall"]
    # micro: tp=2, pred=3, gold=4
    assert abs(o["micro_precision"] - 2 / 3) < 1e-9 and abs(o["micro_recall"] - 0.5) < 1e-9
    # macro: text1 F1=1, text2 P=1/2 R=1/3 F1=0.4
    assert abs(o["macro_f1"] - 0.7) < 1e-9
    assert set(m["by_n_triples"]) == {"1", ">=3"}


def test_error_types():
    G = {("a", "p", "b"), ("a", "q", "c"), ("x", "y", "z")}
    P = {("a", "r", "b"), ("a", "q", "d"), ("zzz", "p", "www")}
    c = classify_errors(P, G, "a b c d")
    assert c["wrong_predicate"] == 1 and c["wrong_object"] == 1 and c["hallucination"] == 1
    assert c["near_miss"] == 2 and c["missing"] == 1


def test_kg_merge():
    kg = KnowledgeGraph.from_outputs(["A_B | p | C", "A B | p | C\nC | q | D"])
    s = kg.stats()
    assert s["n_input_triples"] == 3 and s["n_unique_triples"] == 2 and s["n_entities"] == 3
    gold = KnowledgeGraph.from_gold([["A_B | p | C"]])
    assert kg.compare(gold)["kg_recall"] == 1.0
