"""
agents/critic_router.py -- WHEN the Critic searches past cases vs. decides directly (Part B).

Environment: LOCAL (Mac).

Three routers (config.CRITIC_ROUTER):
  always -- search for every decision (the measured Step 6 behaviour).
  rule   -- code baseline. Search only where the policy is UNCERTAIN: a threshold
            rule whose deciding number is inside the borderline band. Name-only rules
            never search. Routes by uncertainty only; it never outputs a verdict.
  llm    -- agentic: a small LangGraph subgraph
              route -> (search -> grade -> [search again once]) -> judge
            The route step is ONE LLM call returning {"action": "SEARCH"|"DECIDE",
            "query": "..."}; grading stays in code (CorrectiveRetriever), so the model
            can choose WHETHER and WHAT to search but never which cases count as relevant.
            Malformed route output -> fall back to the rule router, and count it.

Every decision gets a trace: routed (search/direct), n_cases shown, llm_calls used,
route_malformed, route_failed, searches run. The trace is filled in place, so it survives even when
the judge step raises (the eval counts that row as malformed).
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable, Optional, TypedDict

from agents.critic_policy import (
    IMPUTERS, MOSTLY_MISSING_SHARE, POLICY_TEXT, SHARE_BAND, SKEW_BAND, decision_quantity,
    relevance_features,
)

ROUTERS = ("always", "rule", "llm")
MAX_SEARCHES = 2  # the first search plus at most one retry

# SHARE_BAND is 0.10 +/- 0.05. Rule 4's limit (0.50) has no band of its own, so the same
# half-width is reused around it rather than inventing a new constant.
_SHARE_HALF_WIDTH = (SHARE_BAND[1] - SHARE_BAND[0]) / 2

JudgeFn = Callable[[dict, Optional[list[str]]], Any]

ROUTER_PROMPT = f"""You are the routing step of a data-preprocessing Critic. You do NOT judge the
transformation. You only decide whether looking up past reviewed cases would help.

{POLICY_TEXT}

Answer SEARCH when the transformation's numbers are close to a limit in the policy, or when you
are unsure which rule applies. Answer DECIDE when a rule settles it by the strategy name alone,
or when the numbers are clearly far from every limit.
For SEARCH, write a short search query naming the strategy, the issue type and the key numbers.

Respond with ONLY a JSON object and nothing else:
{{"action": "SEARCH" or "DECIDE", "query": "<search text, empty for DECIDE>"}}"""

_ACTION = re.compile(r'"action"\s*:\s*"([^"]*)"', re.IGNORECASE)
_QUERY = re.compile(r'"query"\s*:\s*"([^"]*)"', re.IGNORECASE)


def rule_route(evidence: dict) -> str:
    """'search' only when a threshold rule's number sits inside its borderline band."""
    try:
        name, value = decision_quantity(evidence)
        features = relevance_features(evidence)
    except ValueError:
        return "direct"  # no policy rule for this strategy: no precedent can be relevant either
    if name is None:
        return "direct"  # rules 1 and 2: decided by the strategy name alone
    strategy = evidence["strategy"]
    # Rule 3 (drop_column) and rule 4 (every imputer) hinge on the missing share near 50%.
    if strategy == "drop_column" or strategy in IMPUTERS:
        if abs(features["missing_share"] - MOSTLY_MISSING_SHARE) <= _SHARE_HALF_WIDTH:
            return "search"
    if name == "abs_skew":
        return "search" if SKEW_BAND[0] <= value <= SKEW_BAND[1] else "direct"
    if name == "affected_share":
        return "search" if SHARE_BAND[0] <= value <= SHARE_BAND[1] else "direct"
    return "direct"  # rule 8 (median/mode) and rule 6 (a yes/no range check)


def parse_route(text: str) -> tuple[str, Optional[str]]:
    """Router output -> ("SEARCH"|"DECIDE", query or None). Raises ValueError if unusable.
    Pattern match (like parse_judgment) so stray words around the JSON don't matter."""
    match = _ACTION.search(text or "")
    if not match:
        raise ValueError(f"no action in router output: {(text or '')[:200]!r}")
    action = match.group(1).strip().upper()
    if action not in ("SEARCH", "DECIDE"):
        raise ValueError(f"unknown router action {action!r}")
    query = _QUERY.search(text)
    return action, (query.group(1).strip() if query and query.group(1).strip() else None)


def build_route_messages(evidence: dict) -> list[tuple[str, str]]:
    return [("system", ROUTER_PROMPT),
            ("human", json.dumps({"transformation": evidence}, indent=2, default=str))]


class _RouteState(TypedDict, total=False):
    action: str
    query: Optional[str]
    fused: list[str]
    cases: list[str]
    searches: int
    judgment: Any


def build_llm_router_graph(evidence: dict, router_llm, retriever, judge: JudgeFn, trace: dict):
    """route -> (search -> grade -> maybe search again) -> judge, as a LangGraph subgraph.
    Needs a CorrectiveRetriever: the grade step is its label-blind filter."""
    from langgraph.graph import END, START, StateGraph

    from vector_store.retrieval import render_evidence

    def route(state: _RouteState) -> dict:
        trace["llm_calls"] += 1
        try:
            content = router_llm.invoke(build_route_messages(evidence)).content
        except Exception:
            # Route call failed (timeout, runaway output): the route step is optional, so it
            # must never cost the verdict. Fall back to the code router and count it apart
            # from malformed output (the first eval lost 8 rows here before this fix).
            trace["route_failed"] = True
            content = None
        try:
            if content is None:
                raise ValueError("no route output")
            action, query = parse_route(content)
        except ValueError:
            # Malformed: fall back to the code router rather than guess, and count it.
            if not trace.get("route_failed"):
                trace["route_malformed"] = True
            action, query = ("SEARCH" if rule_route(evidence) == "search" else "DECIDE"), None
        trace["routed"] = "search" if action == "SEARCH" else "direct"
        trace["query"] = query
        return {"action": action, "query": query, "searches": 0, "cases": []}

    def search(state: _RouteState) -> dict:
        # First search: the model's own query. Retry: the default rendered evidence.
        text = state.get("query") if state["searches"] == 0 and state.get("query") else render_evidence(evidence)
        trace["searches"] += 1
        return {"fused": retriever.fused_ranking(text), "searches": state["searches"] + 1}

    def grade(state: _RouteState) -> dict:
        graded = retriever.grade(evidence, state["fused"], retriever.share_tol, retriever.skew_tol)
        return {"cases": [retriever.case_text[i] for i, _ in graded[: retriever.max_cases]]}

    def after_grade(state: _RouteState) -> str:
        # Retry only if the first search used the model's own query: re-running the
        # default text would return exactly the same ranking.
        retry_differs = state["searches"] == 1 and state.get("query")
        if not state["cases"] and state["searches"] < MAX_SEARCHES and retry_differs:
            return "search"
        return "judge"

    def judge_node(state: _RouteState) -> dict:
        cases = state.get("cases") or []
        trace["n_cases"] = len(cases)
        trace["llm_calls"] += 1
        return {"judgment": judge(evidence, cases or None)}

    g = StateGraph(_RouteState)
    g.add_node("route", route)
    g.add_node("search", search)
    g.add_node("grade", grade)
    g.add_node("judge", judge_node)
    g.add_edge(START, "route")
    g.add_conditional_edges("route", lambda s: "search" if s["action"] == "SEARCH" else "judge",
                            {"search": "search", "judge": "judge"})
    g.add_edge("search", "grade")
    g.add_conditional_edges("grade", after_grade, {"search": "search", "judge": "judge"})
    g.add_edge("judge", END)
    return g.compile()


def decide(evidence: dict, judge: JudgeFn, retriever=None, router: str = "always",
           router_llm=None, trace: Optional[dict] = None):
    """One Critic judgment with routing. Returns the judge's result; RAISES whatever the
    judge raises (callers count it as malformed / unverified). `trace` is filled in place."""
    if router not in ROUTERS:
        raise ValueError(f"CRITIC_ROUTER must be one of {ROUTERS}, got {router!r}")
    trace = trace if trace is not None else {}
    trace.update(router=router, routed="direct", n_cases=0, llm_calls=0,
                 route_malformed=False, route_failed=False, searches=0, query=None)

    if retriever is not None and router == "llm":
        graph = build_llm_router_graph(evidence, router_llm, retriever, judge, trace)
        return graph.invoke({})["judgment"]

    patterns: list[str] = []
    if retriever is not None and (router == "always" or rule_route(evidence) == "search"):
        trace["routed"] = "search"
        trace["searches"] = 1
        patterns = retriever.retrieve(evidence)
    trace["n_cases"] = len(patterns)
    trace["llm_calls"] += 1
    # [] -> None: with no cases the prompt is byte-for-byte the no-retrieval prompt.
    return judge(evidence, patterns or None)
