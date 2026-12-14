"""
tests/test_adaptive_eval.py -- Part D evaluation plumbing (names, routing metrics, kNN control).
Fakes only. Environment: LOCAL (Mac).
"""
from agents.critic import DecisionJudgment
from agents.critic_router import decide
from evaluation.log_to_mlflow import flatten_metrics
from evaluation.metrics import routing_metrics
from evaluation.run_critic_eval import run, run_knn, run_name
from tests.test_retrieval import fake_embedder
from evaluation.run_critic_eval import build_eval_retriever


def test_run_names_keep_legacy_files_and_name_new_ones():
    # The measured baselines keep their file names, so they are never overwritten by a new name.
    assert run_name(False, "off", "always") == "prompted_ollama"
    assert run_name(True, "off", "always") == "finetuned_ollama"
    assert run_name(False, "hybrid", "always") == "prompted_rag_ollama"
    assert run_name(True, "hybrid", "always") == "finetuned_hybrid_always"
    assert run_name(False, "corrective", "llm") == "prompted_corrective_llm"
    assert run_name(True, "corrective", "rule") == "finetuned_corrective_rule"


def _row(label, prediction, routed, n_cases=0, calls=1, malformed=False):
    return {"label": label, "prediction": prediction, "borderline": False,
            "trace": {"routed": routed, "n_cases": n_cases, "llm_calls": calls,
                      "route_malformed": malformed}}


def test_routing_metrics_on_hand_computed_rows():
    rows = [_row("accept", "accept", "search", 2, 2),
            _row("reject", "accept", "search", 0, 2, malformed=True),
            _row("reject", "reject", "direct", 0, 2),
            _row("accept", None, "direct", 0, 1)]  # malformed verdict counts as accept
    m = routing_metrics(rows)
    assert m["n_searched"] == 2 and m["search_rate"] == 0.5
    assert m["accuracy_searched"] == 0.5 and m["accuracy_direct"] == 1.0
    assert m["n_with_cases"] == 1 and m["accuracy_with_cases"] == 1.0
    assert m["avg_cases_shown"] == 0.5 and m["avg_llm_calls"] == 1.75
    assert m["malformed_route"] == 1
    assert routing_metrics([{"label": "accept", "prediction": "accept", "borderline": False}]) == {}


def test_traced_run_saves_each_rows_trace():
    examples = [{"id": "e1", "scenario": "s", "strategy": "no_action", "borderline": False,
                 "label": "reject", "label_rule": "rule 1: x", "evidence": {"strategy": "no_action"}}]

    def judge(llm, evidence, trace):
        return decide(evidence, lambda ev, p: DecisionJudgment(verdict="reject", reason="r1"),
                      None, "always", None, trace)
    rows = run(examples, None, judge, traced=True)
    assert rows[0]["prediction"] == "reject"
    assert rows[0]["trace"]["routed"] == "direct" and rows[0]["trace"]["llm_calls"] == 1


def test_knn_control_uses_the_nearest_relevant_label_or_accepts():
    retriever = build_eval_retriever("corrective", fake_embedder)
    train_by_id = {}
    from vector_store.case_store import load_store_cases
    for c in load_store_cases("train"):
        train_by_id[c["id"]] = c
    some = list(train_by_id.values())[:5]
    examples = [{**c, "id": f"q{i}"} for i, c in enumerate(some)]
    examples.append({**some[0], "id": "unknown", "evidence": {**some[0]["evidence"], "strategy": "impute_knn"}})
    rows = run_knn(examples, retriever)
    for row, ex in zip(rows[:5], examples[:5]):
        # The query IS a train case, so its own (identical) case is the nearest relevant one.
        assert row["prediction"] == ex["label"] and row["trace"]["llm_calls"] == 0
    assert rows[-1]["prediction"] == "accept" and rows[-1]["trace"]["n_cases"] == 0


def test_mlflow_flattens_routing_numbers():
    flat = flatten_metrics({"accuracy": 0.9, "routing": {"search_rate": 0.3, "avg_llm_calls": 1.4}})
    assert flat["routing_search_rate"] == 0.3 and flat["routing_avg_llm_calls"] == 1.4
