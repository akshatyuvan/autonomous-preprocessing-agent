"""
agents/critic_policy.py -- the Critic's review policy, in ONE place.

Used twice:
  - agents/critic.py puts POLICY_TEXT into the Critic LLM's prompt;
  - evaluation/critic_dataset.py labels examples with label_from_evidence().
So the prompted Critic is told exactly the rules its test labels follow. Without
this, the eval would punish the model for not guessing an unstated policy.

Thresholds are conventions, not laws of nature. What matters is that they are
explicit, applied identically everywhere, and that cases near them are reported
separately ("borderline").
"""
from __future__ import annotations

from typing import Any, Optional

SKEW_LIMIT = 1.0             # mean imputation rejected above this |skew|
MAX_CHANGE_SHARE = 0.10      # removing/losing/capping more than 10% in one step -> reject
MOSTLY_MISSING_SHARE = 0.50  # above this, imputing invents most of the column
SKEW_BAND = (0.7, 1.3)       # |skew| inside this band = borderline for mean imputation
SHARE_BAND = (0.05, 0.15)    # affected share inside this band = borderline for loss rules

ALWAYS_ACCEPT = {"drop_duplicates", "standardize_category", "flag_outlier"}
IMPUTERS = {"impute_mean", "impute_median", "impute_mode", "impute_constant"}
ROW_REMOVERS = {"drop_rows_missing", "drop_outlier_rows"}
CONVERTERS = {"cast_numeric", "parse_datetime"}

POLICY_TEXT = f"""Review policy (apply these rules exactly):
1. no_action is rejected: it leaves the data-quality issue unfixed.
2. drop_duplicates, standardize_category and flag_outlier are accepted.
3. drop_column is accepted only when more than {MOSTLY_MISSING_SHARE:.0%} of the column's values are
   missing (before.missing / before.rows); otherwise it is rejected.
4. Any imputation is rejected when more than {MOSTLY_MISSING_SHARE:.0%} of the values are missing.
5. impute_mean is rejected when |before.skew| > {SKEW_LIMIT}; otherwise it is accepted.
6. impute_constant is rejected when the fill value lies outside [before.min, before.max] of a numeric column.
7. Removing rows (drop_rows_missing, drop_outlier_rows: rows_before - rows_after), losing values in a
   conversion (cast_numeric, parse_datetime: coerced_to_missing) or capping values (cap_iqr: values_capped)
   is rejected when it affects more than {MAX_CHANGE_SHARE:.0%} of the rows or non-missing values;
   otherwise it is accepted.
8. impute_median and impute_mode are accepted unless rule 4 applies."""


def _share(part: float, whole: float) -> float:
    return part / whole if whole else 0.0


def _in_band(value: float, band: tuple[float, float]) -> bool:
    return band[0] <= value <= band[1]


def _missing_share(evidence: dict[str, Any]) -> float:
    before = evidence.get("before") or {}
    return _share(before.get("missing") or 0, before.get("rows") or 0)


def _abs_skew(evidence: dict[str, Any]) -> float:
    return abs((evidence.get("before") or {}).get("skew") or 0.0)


def _fill_in_range(evidence: dict[str, Any]) -> Optional[bool]:
    """True/False when rule 6 can be checked (numeric fill, known range); None otherwise."""
    before, change = evidence.get("before") or {}, evidence.get("change") or {}
    fill, low, high = change.get("fill_value"), before.get("min"), before.get("max")
    if isinstance(fill, (int, float)) and low is not None and high is not None:
        return bool(low <= fill <= high)
    return None


def _affected_share(evidence: dict[str, Any]) -> float:
    """Rule 7's number: share of rows/values removed, lost or capped in one step."""
    strategy = evidence["strategy"]
    before, change = evidence.get("before") or {}, evidence.get("change") or {}
    rows, missing = before.get("rows") or 0, before.get("missing") or 0
    if strategy in ROW_REMOVERS:
        rows_before = change.get("rows_before", 0)
        return _share(rows_before - change.get("rows_after", 0), rows_before)
    if strategy in CONVERTERS:
        attempted = rows - missing - change.get("placeholders_blanked", 0)
        return _share(change.get("coerced_to_missing", 0), attempted)
    if strategy == "cap_iqr":
        return _share(change.get("values_capped", 0), rows - missing)
    # A new strategy with no policy rule yet: say so rather than guess.
    raise ValueError(f"critic_policy has no rule for strategy '{strategy}'")


def decision_quantity(evidence: dict[str, Any]) -> tuple[Optional[str], Any]:
    """
    The ONE number the deciding rule reads: (name, value), or (None, None) for rules
    decided by the strategy name alone (rules 1, 2).
    label_from_evidence uses this, so the two can never drift apart. It may compare
    against thresholds (which rule fires depends on them), so retrieval must NOT use
    it for relevance -- use relevance_features() instead.
    """
    strategy = evidence["strategy"]
    if strategy == "no_action" or strategy in ALWAYS_ACCEPT:
        return None, None
    if strategy == "drop_column":
        return "missing_share", _missing_share(evidence)
    if strategy in IMPUTERS:
        missing_share = _missing_share(evidence)
        if missing_share > MOSTLY_MISSING_SHARE:   # rule 4 overrides 5, 6 and 8
            return "missing_share", missing_share
        if strategy == "impute_mean":
            return "abs_skew", _abs_skew(evidence)
        if strategy == "impute_constant":
            return "fill_in_range", _fill_in_range(evidence)
        return "missing_share", missing_share       # rule 8: median/mode
    return "affected_share", _affected_share(evidence)


def relevance_features(evidence: dict[str, Any]) -> dict[str, Any]:
    """
    Every number ANY rule for this strategy could read, chosen by strategy NAME only.
    Threshold-free and label-free by construction: it never compares a value against
    a policy limit, so retrieval built on it cannot peek at the decision boundary.
    """
    strategy = evidence["strategy"]
    if strategy == "no_action" or strategy in ALWAYS_ACCEPT:
        return {}
    if strategy in ("drop_column", "impute_median", "impute_mode"):
        return {"missing_share": _missing_share(evidence)}
    if strategy == "impute_mean":
        return {"missing_share": _missing_share(evidence), "abs_skew": _abs_skew(evidence)}
    if strategy == "impute_constant":
        return {"missing_share": _missing_share(evidence), "fill_in_range": _fill_in_range(evidence)}
    return {"affected_share": _affected_share(evidence)}


def label_from_evidence(evidence: dict[str, Any]) -> tuple[str, str, bool]:
    """
    Apply POLICY_TEXT to the evidence the Critic sees.
    Returns (label, the rule that decided it, borderline?).

    It reads ONLY the evidence dict, never hidden generator parameters, so the
    label is always derivable from exactly what the model is shown: the task is
    well-posed, and a wrong answer is the model's fault, not missing information.
    """
    strategy = evidence["strategy"]
    name, value = decision_quantity(evidence)  # raises for strategies with no rule

    if strategy == "no_action":
        return "reject", "rule 1: no_action leaves the issue unfixed", False
    if strategy in ALWAYS_ACCEPT:
        return "accept", f"rule 2: {strategy} is a lossless fix", False

    if strategy == "drop_column":
        if value > MOSTLY_MISSING_SHARE:
            return "accept", f"rule 3: {value:.0%} missing, dropping is justified", False
        return "reject", f"rule 3: only {value:.0%} missing, dropping loses real data", False

    if strategy in IMPUTERS:
        if name == "missing_share" and value > MOSTLY_MISSING_SHARE:
            return "reject", f"rule 4: {value:.0%} missing, imputation invents most values", False
        if name == "abs_skew":
            borderline = _in_band(value, SKEW_BAND)
            if value > SKEW_LIMIT:
                return "reject", f"rule 5: |skew| {value:.2f} > {SKEW_LIMIT}", borderline
            return "accept", f"rule 5: |skew| {value:.2f} <= {SKEW_LIMIT}", borderline
        if name == "fill_in_range" and value is False:
            before, change = evidence.get("before") or {}, evidence.get("change") or {}
            return ("reject", f"rule 6: fill {change.get('fill_value')} outside "
                    f"[{before.get('min')}, {before.get('max')}]", False)
        return "accept", f"rule 8: {strategy} with {_missing_share(evidence):.0%} missing", False

    borderline = _in_band(value, SHARE_BAND)
    if value > MAX_CHANGE_SHARE:
        return "reject", f"rule 7: {strategy} affected {value:.1%} > {MAX_CHANGE_SHARE:.0%}", borderline
    return "accept", f"rule 7: {strategy} affected {value:.1%} <= {MAX_CHANGE_SHARE:.0%}", borderline
