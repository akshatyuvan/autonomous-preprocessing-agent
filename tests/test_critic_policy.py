"""
tests/test_critic_policy.py -- decision_quantity / relevance_features refactor.
Environment: LOCAL (Mac). No LLM.
"""
import json

import pytest

from agents import critic_policy
from agents.critic_policy import decision_quantity, label_from_evidence, relevance_features
from evaluation.critic_dataset import build_dataset, split


def _ev(strategy, before=None, change=None):
    return {"strategy": strategy, "before": before or {}, "change": change or {}}


def _read(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


@pytest.fixture(scope="module")
def regenerated():
    # The full 400-example build with the committed seed: the refactor must not move one label.
    examples, _ = build_dataset()
    return split(examples)


def test_refactor_keeps_all_400_labels_rules_and_borderline_flags(regenerated):
    train, test = regenerated
    saved_train = _read("evaluation/data/critic_train.jsonl")
    saved_test = _read("evaluation/data/critic_test.jsonl")
    assert len(train) + len(test) == 400
    for new_rows, saved_rows in ((train, saved_train), (test, saved_test)):
        assert [r["id"] for r in new_rows] == [r["id"] for r in saved_rows]
        for new, saved in zip(new_rows, saved_rows):
            key = (new["label"], new["label_rule"], new["borderline"])
            assert key == (saved["label"], saved["label_rule"], saved["borderline"]), saved["id"]


def test_saved_evidence_relabels_identically():
    # Same check from the other side: the stored evidence alone reproduces every stored label.
    for row in _read("evaluation/data/critic_train.jsonl") + _read("evaluation/data/critic_test.jsonl"):
        assert label_from_evidence(row["evidence"]) == (row["label"], row["label_rule"], row["borderline"])


def test_decision_quantity_for_each_rule():
    assert decision_quantity(_ev("no_action")) == (None, None)
    assert decision_quantity(_ev("flag_outlier")) == (None, None)
    assert decision_quantity(_ev("drop_column", {"rows": 100, "missing": 70})) == ("missing_share", 0.7)
    assert decision_quantity(_ev("impute_mean", {"rows": 100, "missing": 5, "skew": -1.2})) == ("abs_skew", 1.2)
    # Rule 4 wins over rule 5 when most values are missing.
    assert decision_quantity(_ev("impute_mean", {"rows": 100, "missing": 60, "skew": 0.1})) == ("missing_share", 0.6)
    assert decision_quantity(_ev("impute_median", {"rows": 100, "missing": 5})) == ("missing_share", 0.05)
    assert decision_quantity(_ev("impute_constant", {"rows": 100, "missing": 5, "min": 10.0, "max": 90.0},
                                 {"fill_value": 0.0})) == ("fill_in_range", False)
    assert decision_quantity(_ev("impute_constant", {"rows": 100, "missing": 5},
                                 {"fill_value": "Unknown"})) == ("fill_in_range", None)
    assert decision_quantity(_ev("cap_iqr", {"rows": 100, "missing": 0},
                                 {"values_capped": 12})) == ("affected_share", 0.12)


def test_relevance_features_are_chosen_by_strategy_name_only():
    assert relevance_features(_ev("drop_duplicates")) == {}
    assert relevance_features(_ev("impute_mean", {"rows": 100, "missing": 60, "skew": 0.1})) == \
        {"missing_share": 0.6, "abs_skew": 0.1}
    assert relevance_features(_ev("drop_rows_missing", {"rows": 100, "missing": 20},
                                  {"rows_before": 100, "rows_after": 80})) == {"affected_share": 0.2}


def test_relevance_features_ignore_policy_thresholds(monkeypatch):
    # Threshold-blind: moving every limit must not change a single feature.
    evidence = _ev("impute_mean", {"rows": 100, "missing": 60, "skew": 1.4})
    before = relevance_features(evidence)
    monkeypatch.setattr(critic_policy, "MOSTLY_MISSING_SHARE", 0.01)
    monkeypatch.setattr(critic_policy, "SKEW_LIMIT", 99.0)
    monkeypatch.setattr(critic_policy, "MAX_CHANGE_SHARE", 0.99)
    assert relevance_features(evidence) == before


def test_unknown_strategy_still_raises():
    with pytest.raises(ValueError, match="no rule"):
        decision_quantity(_ev("impute_knn", {"rows": 10, "missing": 1}))
    with pytest.raises(ValueError, match="no rule"):
        relevance_features(_ev("impute_knn", {"rows": 10, "missing": 1}))
