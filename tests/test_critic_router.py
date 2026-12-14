"""
tests/test_critic_router.py -- when the Critic searches (always | rule | llm).
Fake LLMs and a fake embedder only. Environment: LOCAL (Mac).
"""
import json
from types import SimpleNamespace

import pytest

import config
from agents import critic as critic_mod
from agents.critic import (
    JSON_FORMAT_INSTRUCTION, RETRIEVAL_NOTE, DecisionJudgment, JsonTextJudge, build_critic_messages,
    critic_node, retrieval_mode,
)
from agents.critic_router import decide, parse_route, rule_route
from tests.test_corrective_retrieval import _case
from tests.test_critic import _decision, _state
from tests.test_retrieval import fake_embedder
from vector_store.retrieval import CorrectiveRetriever, render_evidence


def _ev(strategy, rows=100, missing=5, skew=0.2, change=None, **before):
    return {"strategy": strategy, "issue": {"type": "missing_values"},
            "before": {"rows": rows, "missing": missing, "skew": skew, **before}, "change": change or {}}


class _Judge:
    """Records what the judge was given; returns a fixed verdict."""

    def __init__(self):
        self.calls = []

    def __call__(self, evidence, patterns):
        self.calls.append(patterns)
        return DecisionJudgment(verdict="accept", reason="ok")


class _RouterLLM:
    def __init__(self, content):
        self.content, self.calls = content, 0

    def invoke(self, messages):
        self.calls += 1
        return SimpleNamespace(content=self.content)


class _ListRetriever:
    def __init__(self, cases):
        self.cases, self.calls = cases, 0

    def retrieve(self, evidence, query_text=None):
        self.calls += 1
        return list(self.cases)


def _corrective(cases):
    r = CorrectiveRetriever(cases, fake_embedder)
    r.queries = []
    original = r.fused_ranking

    def recording(text):
        r.queries.append(text)
        return original(text)
    r.fused_ranking = recording
    return r


# ---------------------------------------------------------------- rule router
@pytest.mark.parametrize("evidence, expected", [
    (_ev("no_action"), "direct"),
    (_ev("drop_duplicates"), "direct"),
    (_ev("impute_median", missing=5), "direct"),
    (_ev("impute_median", missing=48), "search"),       # rule 4 could apply
    (_ev("impute_mean", skew=0.9), "search"),           # inside SKEW_BAND
    (_ev("impute_mean", skew=0.2), "direct"),
    (_ev("impute_mean", skew=2.5), "direct"),
    (_ev("drop_column", missing=52), "search"),
    (_ev("drop_column", missing=80), "direct"),
    (_ev("impute_constant", change={"fill_value": 0.0}, min=10.0, max=90.0), "direct"),
    (_ev("cap_iqr", missing=0, change={"values_capped": 12}), "search"),
    (_ev("cap_iqr", missing=0, change={"values_capped": 30}), "direct"),
    (_ev("impute_knn"), "direct"),
])
def test_rule_router_searches_only_near_a_threshold(evidence, expected):
    assert rule_route(evidence) == expected


def test_rule_router_only_ever_says_search_or_direct():
    # It routes by uncertainty; it can never emit (or leak) a verdict.
    with open("evaluation/data/critic_test.jsonl") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    assert {rule_route(r["evidence"]) for r in rows} <= {"search", "direct"}


# ---------------------------------------------------------------- parsing
def test_parse_route_accepts_json_with_noise_and_any_case():
    assert parse_route('Sure: {"action": "search", "query": "impute_mean skew 0.9"}') == \
        ("SEARCH", "impute_mean skew 0.9")
    assert parse_route('{"action": "DECIDE", "query": ""}') == ("DECIDE", None)


@pytest.mark.parametrize("text", ["", "SEARCH", '{"action": "maybe"}', '{"verdict": "accept"}'])
def test_parse_route_rejects_unusable_output(text):
    with pytest.raises(ValueError):
        parse_route(text)


# ---------------------------------------------------------------- always / rule
def test_always_router_searches_and_passes_cases():
    judge, retriever, trace = _Judge(), _ListRetriever(["case A"]), {}
    decide(_ev("impute_median"), judge, retriever, "always", trace=trace)
    assert judge.calls == [["case A"]]
    assert trace["routed"] == "search" and trace["n_cases"] == 1 and trace["llm_calls"] == 1


def test_rule_router_skips_search_for_clear_cases():
    judge, retriever, trace = _Judge(), _ListRetriever(["case A"]), {}
    decide(_ev("no_action"), judge, retriever, "rule", trace=trace)
    assert retriever.calls == 0 and judge.calls == [None]
    assert trace["routed"] == "direct" and trace["n_cases"] == 0


def test_empty_search_result_judges_with_the_plain_prompt():
    judge, trace = _Judge(), {}
    decide(_ev("impute_mean", skew=0.9), judge, _ListRetriever([]), "rule", trace=trace)
    assert judge.calls == [None]  # [] becomes None -> byte-for-byte no-retrieval prompt
    assert trace["routed"] == "search" and trace["n_cases"] == 0


def test_unknown_router_is_refused():
    with pytest.raises(ValueError, match="CRITIC_ROUTER"):
        decide(_ev("no_action"), _Judge(), None, "sometimes")


# ---------------------------------------------------------------- llm router
def test_llm_router_decide_goes_straight_to_the_judge():
    r = _corrective([_case("a", skew=0.9)])
    judge, router, trace = _Judge(), _RouterLLM('{"action": "DECIDE", "query": ""}'), {}
    decide(_case("q", skew=0.9)["evidence"], judge, r, "llm", router, trace)
    assert r.queries == [] and judge.calls == [None]
    assert trace["routed"] == "direct" and trace["llm_calls"] == 2 and router.calls == 1


def test_llm_router_search_uses_the_models_query_and_code_grading():
    r = _corrective([_case("a", skew=0.95), _case("b", strategy="impute_median")])
    judge, trace = _Judge(), {}
    router = _RouterLLM('{"action": "SEARCH", "query": "impute_mean skew near 1"}')
    decide(_case("q", skew=0.9)["evidence"], judge, r, "llm", router, trace)
    assert r.queries == ["impute_mean skew near 1"]
    assert len(judge.calls[0]) == 1 and "impute_mean" in judge.calls[0][0]  # other strategy filtered out
    assert trace["routed"] == "search" and trace["n_cases"] == 1 and trace["llm_calls"] == 2


def test_llm_router_retries_once_with_the_default_query_then_judges_without_cases():
    r = _corrective([_case("far", skew=3.0)])  # nothing within tolerance
    judge, trace = _Judge(), {}
    query = _case("q", skew=0.9)["evidence"]
    decide(query, judge, r, "llm", _RouterLLM('{"action": "SEARCH", "query": "my query"}'), trace)
    assert r.queries == ["my query", render_evidence(query)]
    assert judge.calls == [None] and trace["searches"] == 2 and trace["n_cases"] == 0


def test_malformed_route_falls_back_to_the_rule_router_and_is_counted():
    r = _corrective([_case("a", skew=0.95)])
    judge, trace = _Judge(), {}
    decide(_case("q", skew=0.9)["evidence"], judge, r, "llm", _RouterLLM("I think accept"), trace)
    assert trace["route_malformed"] is True
    assert trace["routed"] == "search"  # rule router: skew 0.9 is inside the band
    assert r.queries == [render_evidence(_case("q", skew=0.9)["evidence"])]


def test_trace_survives_a_judge_failure():
    def broken(evidence, patterns):
        raise ValueError("no verdict")
    trace = {}
    with pytest.raises(ValueError):
        decide(_ev("no_action"), broken, None, "always", trace=trace)
    assert trace["llm_calls"] == 1


# ---------------------------------------------------------------- fine-tuned prompt format
class _RecordingChat:
    def __init__(self):
        self.messages = []

    def invoke(self, messages):
        self.messages.append(messages)
        return SimpleNamespace(content='{"reason": "r", "verdict": "accept"}')


def test_finetuned_prompt_with_zero_cases_is_todays_prompt():
    chat, evidence = _RecordingChat(), _ev("impute_median")
    decide(evidence, lambda ev, p: critic_mod.judge_with_llm(JsonTextJudge(chat), ev, p),
           _ListRetriever([]), "always")
    expected = build_critic_messages(evidence)
    expected[-1] = (expected[-1][0], expected[-1][1] + JSON_FORMAT_INSTRUCTION)
    assert chat.messages[0] == expected


def test_finetuned_prompt_with_cases_appends_cases_and_note_keeps_json_format():
    chat, evidence = _RecordingChat(), _ev("impute_median")
    decide(evidence, lambda ev, p: critic_mod.judge_with_llm(JsonTextJudge(chat), ev, p),
           _ListRetriever(["case A"]), "always")
    system, human = chat.messages[0]
    assert system[1].endswith(RETRIEVAL_NOTE)
    assert human[1].endswith(JSON_FORMAT_INSTRUCTION)
    assert json.loads(human[1][: -len(JSON_FORMAT_INSTRUCTION)])["similar_cases"] == ["case A"]


# ---------------------------------------------------------------- config + live wiring
def test_retrieval_mode_alias_and_validation(monkeypatch):
    assert retrieval_mode() == "off"
    monkeypatch.setattr(config, "CRITIC_RETRIEVAL", True)
    assert retrieval_mode() == "hybrid"  # old flag still works
    monkeypatch.setattr(config, "CRITIC_RETRIEVAL_MODE", "corrective")
    assert retrieval_mode() == "corrective"  # explicit mode wins
    monkeypatch.setattr(config, "CRITIC_RETRIEVAL_MODE", "magic")
    with pytest.raises(ValueError):
        retrieval_mode()


def test_finetuned_critic_gets_corrective_only_when_asked(monkeypatch):
    monkeypatch.setattr(config, "CRITIC_MODEL", "critic-ft")
    calls = []
    monkeypatch.setattr(critic_mod, "_get_retriever", lambda: calls.append(1))
    monkeypatch.setattr(config, "CRITIC_RETRIEVAL_MODE", "hybrid")
    critic_node(_state([_decision("clean_r1_001")]))
    assert calls == []  # hybrid measurably hurt the fine-tuned model: never requested
    monkeypatch.setattr(config, "CRITIC_RETRIEVAL_MODE", "corrective")
    critic_node(_state([_decision("clean_r1_002")]))
    assert calls == [1]


def test_critic_node_logs_a_trace_per_llm_judged_decision(monkeypatch):
    monkeypatch.setattr(config, "CRITIC_ROUTER", "rule")
    monkeypatch.setattr(critic_mod, "_get_retriever", lambda: _ListRetriever(["case A"]))
    out = critic_node(_state([_decision("clean_r1_001")]))
    traces = out["critic"]["current_verdict"]["decision_traces"]
    assert len(traces) == 1
    t = traces[0]
    assert t["decision_id"] == "clean_r1_001" and t["verdict"] == "accept"
    assert t["routed"] in ("search", "direct") and t["llm_calls"] == 1 and "evidence" in t


def test_failed_route_call_falls_back_to_the_rule_router_and_still_judges():
    # A timed-out route call must not cost the verdict (8 rows were lost to this once).
    class _Timeout:
        def invoke(self, messages):
            raise TimeoutError("Request timed out.")
    r = _corrective([_case("a", skew=0.95)])
    judge, trace = _Judge(), {}
    out = decide(_case("q", skew=0.9)["evidence"], judge, r, "llm", _Timeout(), trace)
    assert out is not None and len(judge.calls) == 1
    assert trace["route_failed"] is True and trace["route_malformed"] is False
    assert trace["routed"] == "search" and trace["llm_calls"] == 2


def test_failed_route_call_on_a_name_only_rule_decides_directly():
    class _Timeout:
        def invoke(self, messages):
            raise TimeoutError("Request timed out.")
    r = _corrective([_case("a", skew=0.95)])
    judge, trace = _Judge(), {}
    ev = dict(_case("q", skew=0.9)["evidence"], strategy="no_action")
    decide(ev, judge, r, "llm", _Timeout(), trace)
    assert trace["route_failed"] is True and trace["routed"] == "direct" and judge.calls == [None]


def test_truncated_route_output_keeps_the_action_and_uses_the_default_query():
    # The router call is capped at ROUTE_MAX_TOKENS, so its JSON can be cut mid-query.
    assert parse_route('{"action": "SEARCH", "query": "cast_numeric 22/336, 22/336,') == ("SEARCH", None)


def test_router_llm_cap_is_sent_as_raw_max_tokens(monkeypatch):
    # LangChain's own max_tokens becomes max_completion_tokens, which Ollama ignores.
    # Builds the client only (no request is sent); undo() removes conftest's fake router.
    import agents.critic as critic_mod
    monkeypatch.undo()
    monkeypatch.setattr(critic_mod.config, "LLM_PROVIDER", "ollama")
    bound = critic_mod._get_router_llm("llama3.2:3b")
    assert bound.kwargs["extra_body"] == {"max_tokens": critic_mod.ROUTE_MAX_TOKENS}
