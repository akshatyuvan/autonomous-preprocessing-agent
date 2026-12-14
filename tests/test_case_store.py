"""
tests/test_case_store.py -- the growing, human-verified case store (Part C).
Fake embedder, tmp directories (conftest), no LLM. Environment: LOCAL (Mac).
"""
import builtins
import json

import numpy as np
import pytest

import config
from evaluation import run_critic_eval
from tests.test_retrieval import fake_embedder
from vector_store import case_store as cs
from vector_store.retrieval import CorrectiveRetriever, load_cases


def _read(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


TEST_ROWS = _read("evaluation/data/critic_test.jsonl")


def _evidence(missing=7, skew=0.4, strategy="impute_mean"):
    return {"issue": {"type": "missing_values", "severity": "medium"}, "strategy": strategy,
            "column": "live_col", "change": {}, "after": {},
            "before": {"rows": 211, "missing": missing, "skew": skew}}


def _state(traces, session="run-1"):
    return {"metadata": {"session_id": session},
            "critic": {"verdicts": [{"decision_traces": traces}, {}]}}


def _trace(evidence, verdict="accept", decision_id="d1"):
    return {"decision_id": decision_id, "evidence": evidence, "verdict": verdict,
            "routed": "search", "n_cases": 2, "llm_calls": 1}


def _record_opens(monkeypatch):
    opened = []
    real_open = builtins.open

    def recording(file, *args, **kwargs):
        opened.append(str(file))
        return real_open(file, *args, **kwargs)
    monkeypatch.setattr(builtins, "open", recording)
    return opened


def _poison_verified():
    # A verified case that must never reach the evaluation store.
    case = cs.to_verified_case({"evidence_sha": "f" * 64, "evidence": _evidence(), "run_id": "x",
                                "policy_label": "accept", "policy_rule": "rule 5", "borderline": False},
                               "now")
    cs._append_jsonl(cs.verified_path(), [case])
    return case


# ---------------------------------------------------------------- hashing
def test_hash_ignores_key_order_and_numpy_types():
    a = {"strategy": "impute_mean", "before": {"rows": 10, "skew": 0.5}}
    b = {"before": {"skew": np.float64(0.5), "rows": np.int64(10)}, "strategy": "impute_mean"}
    assert cs.evidence_hash(a) == cs.evidence_hash(b)


# ---------------------------------------------------------------- pending queue
def test_enqueue_records_policy_label_critic_verdict_and_run():
    n = cs.enqueue_from_state(_state([_trace(_evidence(skew=1.4), verdict="accept")]), now="t0")
    assert n == 1
    row = _read(cs.pending_path())[0]
    assert row["critic_verdict"] == "accept"
    assert row["policy_label"] == "reject" and row["policy_rule"].startswith("rule 5")
    assert row["run_id"] == "run-1" and row["timestamp"] == "t0"
    assert row["evidence_sha"] == cs.evidence_hash(row["evidence"])


def test_enqueue_deduplicates_and_skips_train_and_test_rows():
    train_ev = load_cases()[0]["evidence"]
    traces = [_trace(_evidence()), _trace(_evidence()), _trace(train_ev), _trace(TEST_ROWS[0]["evidence"])]
    assert cs.enqueue(traces, "run-1") == 1
    assert cs.enqueue([_trace(_evidence())], "run-2") == 0  # already pending


def test_strategy_without_a_rule_is_queued_with_null_label_and_never_promoted():
    cs.enqueue([_trace(_evidence(strategy="impute_knn"))], "run-1")
    row = _read(cs.pending_path())[0]
    assert row["policy_label"] is None
    promoted, why = cs.promote(row, approved=True)
    assert not promoted and "never promotes" in why
    assert not cs.verified_path().exists()


# ---------------------------------------------------------------- promotion
def test_approval_stores_the_policy_label_never_the_critic_verdict():
    cs.enqueue([_trace(_evidence(skew=1.4), verdict="accept")], "run-1")  # Critic wrong
    row = _read(cs.pending_path())[0]
    assert cs.promote(row, approved=False) == (False, "rejected by reviewer")
    promoted, _ = cs.promote(row, approved=True)
    assert promoted
    case = cs.verified_cases()[0]
    assert case["label"] == "reject" and case["source"] == "verified"
    assert cs.promote(row, approved=True) == (False, "duplicate of a stored case")


def test_test_set_evidence_is_refused_even_if_approved():
    ev = TEST_ROWS[3]["evidence"]
    row = {"evidence_sha": cs.evidence_hash(ev), "evidence": ev, "run_id": "r",
           "policy_label": TEST_ROWS[3]["label"], "policy_rule": TEST_ROWS[3]["label_rule"],
           "borderline": False}
    assert cs.promote(row, approved=True) == (False, "matches a test-set row")


def test_every_test_row_is_blocked():
    blocked = cs.test_hashes()
    assert len(blocked) == len({cs.evidence_hash(r["evidence"]) for r in TEST_ROWS})
    assert cs.enqueue([_trace(r["evidence"]) for r in TEST_ROWS], "run-1") == 0


def test_review_cli_approve_reject_skip():
    cs.enqueue([_trace(_evidence(skew=0.1), decision_id="a"),
                _trace(_evidence(skew=0.2), decision_id="b"),
                _trace(_evidence(skew=0.3), decision_id="c")], "run-1")
    answers = iter(["a", "r", "s"])
    counts = cs.review(input_fn=lambda _: next(answers), print_fn=lambda *a, **k: None)
    assert counts == {"promoted": 1, "rejected": 1, "skipped": 1, "refused": 0}
    assert [r["decision_id"] for r in _read(cs.pending_path())] == ["c"]
    assert len(cs.verified_cases()) == 1 and len(_read(cs.rejected_path())) == 1


# ---------------------------------------------------------------- stores
def test_every_case_has_a_source():
    _poison_verified()
    sources = {c["source"] for c in cs.load_store_cases("live")}
    assert sources == {"train", "verified"}
    assert {c["source"] for c in cs.load_store_cases("train")} == {"train"}
    with pytest.raises(ValueError):
        cs.load_store_cases("everything")


def test_train_store_never_opens_verified_jsonl(monkeypatch):
    _poison_verified()
    opened = _record_opens(monkeypatch)
    cases = cs.load_store_cases("train")
    assert len(cases) == 300
    assert not any("verified" in path for path in opened)


def test_eval_path_never_loads_verified_even_when_live_is_configured(monkeypatch):
    poison = _poison_verified()
    monkeypatch.setattr(config, "CASE_STORE", "live")
    opened = _record_opens(monkeypatch)
    r = run_critic_eval.build_eval_retriever("corrective", fake_embedder)
    assert len(r.ids) == 300 and poison["id"] not in r.ids
    assert not any("verified" in path for path in opened)


def test_live_store_is_persistent_and_grows_incrementally():
    embedded = []

    def counting_embedder(texts):
        embedded.append(len(texts))
        return fake_embedder(texts)

    first = cs.open_retriever(CorrectiveRetriever, "live", counting_embedder)
    assert sum(embedded) == 300 and len(first.ids) == 300

    cs.enqueue([_trace(_evidence(skew=1.4))], "run-1")
    assert cs.promote(_read(cs.pending_path())[0], approved=True)[0]
    assert sum(embedded) == 301  # only the new case was embedded, into the open retriever
    new_id = cs.verified_cases()[0]["id"]
    assert new_id in first.ids and first.collection.count() == 301

    embedded.clear()
    again = cs.open_retriever(CorrectiveRetriever, "live", counting_embedder)
    assert sum(embedded) == 0  # reopened from disk: nothing re-embedded
    assert new_id in again.ids
    assert new_id in again.search(_evidence(skew=1.4))
