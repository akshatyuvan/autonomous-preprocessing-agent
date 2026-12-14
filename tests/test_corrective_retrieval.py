"""
tests/test_corrective_retrieval.py -- the label- and threshold-blind relevance gate.
Fake embedder only: no model download, no LLM. Environment: LOCAL (Mac).
"""
import math

import pytest

from agents import critic_policy
from agents.critic import build_critic_messages
from evaluation.critic_dataset import build_dataset
from tests.test_retrieval import fake_embedder
from vector_store.retrieval import CorrectiveRetriever, scaled_distance

TOLS = {"share_tol": 0.05, "skew_tol": 0.2}


def _case(case_id, strategy="impute_mean", issue="missing_values", rows=100, missing=10,
          skew=0.5, label="accept", change=None, before_extra=None):
    before = {"rows": rows, "missing": missing, "skew": skew, **(before_extra or {})}
    return {"id": case_id, "label": label, "label_rule": f"rule for {case_id}",
            "evidence": {"issue": {"type": issue, "severity": "medium"}, "strategy": strategy,
                         "column": "amount", "change": change or {}, "before": before, "after": {}}}


@pytest.fixture(scope="module")
def dataset():
    return build_dataset(n=40, seed=7)[0]


def test_scaled_distance_divides_each_gap_by_its_own_tolerance():
    q = {"missing_share": 0.10, "abs_skew": 0.90}
    assert scaled_distance(q, {"missing_share": 0.12, "abs_skew": 1.00}, 0.05, 0.2) == pytest.approx(0.5)
    assert scaled_distance(q, {"missing_share": 0.20, "abs_skew": 0.90}, 0.05, 0.2) == pytest.approx(2.0)
    assert scaled_distance({"fill_in_range": True}, {"fill_in_range": False}, 1, 1) == math.inf
    assert scaled_distance({}, {}, 0.05, 0.2) == 0.0  # name-only strategies: every case is equally relevant


def test_keeps_within_tolerance_sorted_by_scaled_distance():
    cases = [_case("near", skew=0.95), _case("mid", skew=1.05), _case("far", skew=1.20),
             _case("share_far", skew=0.90, missing=30), _case("other_strategy", strategy="impute_median")]
    r = CorrectiveRetriever(cases, fake_embedder, **TOLS)
    ids = r.search(_case("q", skew=0.90)["evidence"])
    # near: 0.25, mid: 0.75 (kept, <= 1); far: 1.5 and share_far: 4.0 are dropped.
    assert ids == ["near", "mid"]


def test_fill_in_range_must_match_exactly():
    inside = _case("inside", strategy="impute_constant", change={"fill_value": 50.0},
                   before_extra={"min": 10.0, "max": 90.0})
    outside = _case("outside", strategy="impute_constant", change={"fill_value": 0.0},
                    before_extra={"min": 10.0, "max": 90.0})
    r = CorrectiveRetriever([inside, outside], fake_embedder, **TOLS)
    assert r.search(outside["evidence"]) == ["outside"]


def test_returns_at_most_three_same_strategy_and_issue(dataset):
    r = CorrectiveRetriever(dataset, fake_embedder, **TOLS)
    by_id = {c["id"]: c for c in dataset}
    for c in dataset:
        ids = r.search(c["evidence"])
        assert len(ids) <= 3
        for i in ids:
            assert by_id[i]["evidence"]["strategy"] == c["evidence"]["strategy"]
            assert by_id[i]["evidence"]["issue"]["type"] == c["evidence"]["issue"]["type"]


def test_identical_case_comes_first_and_exclude_removes_it(dataset):
    r = CorrectiveRetriever(dataset, fake_embedder, **TOLS)
    target = dataset[5]
    assert r.search(target["evidence"])[0] == target["id"]
    assert target["id"] not in r.search(target["evidence"], exclude=[target["id"]])


def test_flipped_labels_return_the_same_ids(dataset):
    # Label-blind: swapping every label (and rule text) must not move a single result.
    flipped = [{**c, "label": "reject" if c["label"] == "accept" else "accept",
                "label_rule": "flipped"} for c in dataset]
    a = CorrectiveRetriever(dataset, fake_embedder, **TOLS)
    b = CorrectiveRetriever(flipped, fake_embedder, **TOLS)
    for c in dataset:
        assert a.search(c["evidence"]) == b.search(c["evidence"]), c["id"]


def test_policy_thresholds_do_not_change_results(dataset, monkeypatch):
    # Threshold-blind: move every policy limit; the same ids must come back.
    r = CorrectiveRetriever(dataset, fake_embedder, **TOLS)
    before = [r.search(c["evidence"]) for c in dataset]
    monkeypatch.setattr(critic_policy, "SKEW_LIMIT", 0.01)
    monkeypatch.setattr(critic_policy, "MAX_CHANGE_SHARE", 0.99)
    monkeypatch.setattr(critic_policy, "MOSTLY_MISSING_SHARE", 0.01)
    assert [r.search(c["evidence"]) for c in dataset] == before


def test_custom_query_text_is_still_graded_on_the_real_evidence(dataset):
    r = CorrectiveRetriever(dataset, fake_embedder, **TOLS)
    target = dataset[5]
    ids = r.search(target["evidence"], query_text="something entirely unrelated")
    by_id = {c["id"]: c for c in dataset}
    assert all(by_id[i]["evidence"]["strategy"] == target["evidence"]["strategy"] for i in ids)


def test_unknown_strategy_or_no_match_gives_empty_list_and_the_plain_prompt():
    r = CorrectiveRetriever([_case("a")], fake_embedder, **TOLS)
    unknown = _case("q", strategy="impute_knn")["evidence"]
    assert r.retrieve(unknown) == []
    no_match = _case("q", strategy="drop_column")["evidence"]
    patterns = r.retrieve(no_match)
    assert patterns == []
    # Byte-for-byte the no-retrieval prompt.
    assert build_critic_messages(no_match, patterns) == build_critic_messages(no_match)


def test_pool_limits_the_candidates_that_are_graded():
    cases = [_case(f"c{i}", skew=0.5 + i * 0.01) for i in range(6)]
    full = CorrectiveRetriever(cases, fake_embedder, **TOLS)
    tiny = CorrectiveRetriever(cases, fake_embedder, **TOLS, pool=1)
    assert len(full.search(cases[0]["evidence"])) == 3
    assert len(tiny.search(cases[0]["evidence"])) == 1


def test_tolerance_search_reports_every_grid_point_and_a_choice(dataset):
    from vector_store import tune_tolerance
    result = tune_tolerance.evaluate_grid(dataset, fake_embedder)
    assert len(result["grid"]) == len(tune_tolerance.SHARE_GRID) * len(tune_tolerance.SKEW_GRID)
    for g in result["grid"]:
        assert g["score"] == g["agree"] - g["disagree"]
        assert 0 <= g["coverage"] <= 1 and 0 <= g["fewer_than_max_share"] <= 1
    best = result["raw_argmax"]["score"]
    assert result["chosen"]["score"] >= (1 - tune_tolerance.PLATEAU) * best


def test_tolerance_search_never_reads_the_test_split():
    import inspect
    from vector_store import tune_tolerance
    source = inspect.getsource(tune_tolerance)
    assert "critic_test" not in source and "TRAIN_PATH" in source
