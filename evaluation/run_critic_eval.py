"""
evaluation/run_critic_eval.py -- Critic on the held-out test set (Steps 5-6).

Environment: LOCAL (Mac), Ollama menu-bar app running.
  Prompted baseline:            python -m evaluation.run_critic_eval
  Prompted + hybrid retrieval:  python -m evaluation.run_critic_eval --retrieval
  Adaptive RAG (Part D):        python -m evaluation.run_critic_eval --retrieval-mode corrective --router rule
                                (--router always | rule | llm; saved as <model>_<mode>_<router>)
  No-LLM control:               python -m evaluation.run_critic_eval --knn
  Smoke test (not saved):       add --limit 5
  Retrieval ALWAYS searches the frozen 300 train cases (CASE_STORE=train), never verified ones.
  Re-score a saved run:         python -m evaluation.run_critic_eval --rescore prompted_ollama
                                (recomputes metrics from saved predictions; no LLM calls)

Uses the PRODUCTION path (agents.critic._get_llm + judge_with_llm), so the result
describes the Critic the pipeline actually runs. These local Ollama numbers are the
prompted baselines; the final 4-row table is re-run in ONE Colab environment.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Callable

from openai import APIConnectionError, APITimeoutError

import agents.critic as critic  # module import: _get_llm is looked up at call time
import config
from agents.critic_router import ROUTERS, decide
from evaluation.metrics import critic_metrics, routing_metrics

TEST_PATH = Path("evaluation/data/critic_test.jsonl")
RESULTS_DIR = Path("evaluation/results")


def load_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _rule(example: dict) -> str:
    # "rule 7: drop_rows_missing affected 12.7% > 10%" -> "rule 7"
    return example.get("label_rule", "").split(":")[0]


def run(examples: list[dict], llm, judge: Callable = critic.judge_with_llm,
        traced: bool = False) -> list[dict]:
    """Judge every example. Malformed output is recorded (prediction None), never fatal.
    traced=True: judge(llm, evidence, trace) fills a per-row routing trace, saved with the row."""
    rows = []
    for i, ex in enumerate(examples, start=1):
        start = time.perf_counter()
        trace: dict = {}
        try:
            judgment = judge(llm, ex["evidence"], trace) if traced else judge(llm, ex["evidence"])
            prediction, reason, error = judgment.verdict, judgment.reason, None
        except APIConnectionError as exc:
            if not isinstance(exc, APITimeoutError):
                # Ollama isn't reachable: abort rather than record 100 fake "malformed" rows.
                raise RuntimeError("LLM endpoint unreachable. Is the Ollama app running?") from exc
            prediction, reason, error = None, "", f"timeout: {exc}"
        except Exception as exc:  # unparseable output / no tool call -> malformed
            prediction, reason, error = None, "", f"{type(exc).__name__}: {exc}"[:300]
        seconds = round(time.perf_counter() - start, 2)
        row = {
            "id": ex["id"], "scenario": ex["scenario"], "strategy": ex["strategy"],
            "borderline": ex["borderline"], "rule": _rule(ex), "label": ex["label"],
            "prediction": prediction, "reason": reason, "error": error, "seconds": seconds,
        }
        if traced:
            row["trace"] = trace
        rows.append(row)
        mark = "MALFORMED" if prediction is None else ("ok" if prediction == ex["label"] else "WRONG")
        route = f" {trace.get('routed')}/{trace.get('n_cases')}c" if traced else ""
        print(f"[{i:3d}/{len(examples)}] {ex['id']} {ex['strategy']:<22} "
              f"label={ex['label']:<6} pred={str(prediction):<6} {mark}{route} ({seconds}s)")
    return rows


def run_knn(examples: list[dict], retriever) -> list[dict]:
    """No-LLM control: the label of the closest RELEVANT train case; accept if none.
    If this matches the LLM runs, the gain comes from retrieval, not the model."""
    labels = {c["id"]: c["label"] for c in retriever_cases(retriever)}
    rows = []
    for ex in examples:
        ids = retriever.search(ex["evidence"])
        prediction = labels[ids[0]] if ids else "accept"
        rows.append({
            "id": ex["id"], "scenario": ex["scenario"], "strategy": ex["strategy"],
            "borderline": ex["borderline"], "rule": _rule(ex), "label": ex["label"],
            "prediction": prediction, "reason": f"nearest relevant case {ids[0]}" if ids else "no relevant case",
            "error": None, "seconds": 0.0,
            "trace": {"routed": "search", "n_cases": len(ids), "llm_calls": 0, "route_malformed": False},
        })
    return rows


def retriever_cases(retriever) -> list[dict]:
    # Labels are read HERE, by the control's decision rule, never by the retriever.
    from vector_store.case_store import load_store_cases
    known = set(retriever.ids)
    return [c for c in load_store_cases("train") if c["id"] in known]


def run_name(finetuned: bool, mode: str, router: str) -> str:
    """Legacy names for the four measured conditions; <model>_<mode>_<router> otherwise."""
    model = "finetuned" if finetuned else "prompted"
    if router == "always" and mode == "off":
        return f"{model}_ollama"
    if router == "always" and mode == "hybrid" and not finetuned:
        return "prompted_rag_ollama"
    return f"{model}_{mode}_{router}"


def build_eval_retriever(mode: str, embedder):
    """The evaluation ALWAYS searches the frozen 300 train cases (CASE_STORE=train),
    whatever .env says, so new numbers stay comparable with the old ones; verified
    live cases are never loaded here."""
    from vector_store.case_store import open_retriever
    from vector_store.retrieval import CorrectiveRetriever, HybridRetriever
    if mode == "off":
        return None
    cls = {"hybrid": HybridRetriever, "corrective": CorrectiveRetriever}[mode]
    return open_retriever(cls, "train", embedder)


def rescore(name: str) -> None:
    """Recompute metrics for a saved run (e.g. after adding a new metric). No LLM calls."""
    path = RESULTS_DIR / f"{name}.json"
    data = json.loads(path.read_text())
    rules = {ex["id"]: _rule(ex) for ex in load_jsonl(TEST_PATH)}
    for row in data["predictions"]:
        row["rule"] = rules[row["id"]]
    data["metrics"] = critic_metrics(data["predictions"])
    routing = routing_metrics(data["predictions"])
    if routing:
        data["metrics"]["routing"] = routing
    path.write_text(json.dumps(data, indent=2))
    print(json.dumps(data["metrics"], indent=2))
    print(f"\nRe-scored {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the Critic on the test set.")
    parser.add_argument("--limit", type=int, default=None, help="only the first N rows; not saved")
    parser.add_argument("--retrieval", action="store_true", help="alias for --retrieval-mode hybrid")
    parser.add_argument("--retrieval-mode", choices=["off", "hybrid", "corrective"], default=None)
    parser.add_argument("--router", choices=list(ROUTERS), default="always")
    parser.add_argument("--knn", action="store_true", help="no-LLM nearest-relevant-case control")
    parser.add_argument("--name", default=None, help="results file name")
    parser.add_argument("--rescore", default=None, help="re-score a saved run by name")
    args = parser.parse_args()

    if args.rescore:
        rescore(args.rescore)
        return

    mode = args.retrieval_mode or ("hybrid" if args.retrieval else "off")
    if args.router != "always" and mode == "off":
        parser.error("--router rule/llm decides WHEN to search, so it needs --retrieval-mode")
    if args.router == "llm" and mode != "corrective":
        parser.error("--router llm grades with the corrective filter: use --retrieval-mode corrective")

    examples = load_jsonl(TEST_PATH)
    if args.limit:
        examples = examples[: args.limit]

    retriever = None
    if mode != "off" or args.knn:
        from vector_store.retrieval import default_embedder
        print("Building the FROZEN train store (300 cases; verified live cases are never used here)...")
        retriever = build_eval_retriever("corrective" if args.knn else mode, default_embedder())

    started = time.perf_counter()
    if args.knn:
        name = args.name or "knn_corrective"
        provider, model, router_model = "none", "none", None
        rows = run_knn(examples, retriever)
    else:
        finetuned = bool(config.CRITIC_MODEL)
        name = args.name or run_name(finetuned, mode, args.router)
        provider = config.LLM_PROVIDER.strip().lower()
        model = config.CRITIC_MODEL or (config.OLLAMA_MODEL if provider == "ollama" else config.LLM_MODEL)
        router_llm, router_model = None, None
        if args.router == "llm":
            # The route step always uses the BASE model (critic-ft only learned verdicts).
            router_model = config.OLLAMA_MODEL if provider == "ollama" else config.LLM_MODEL
            router_llm = critic._get_router_llm(router_model)
        print(f"Evaluating {len(examples)} examples with {provider}:{model} "
              f"(retrieval={mode}, router={args.router}{', route model ' + router_model if router_model else ''})\n")
        llm = critic._get_llm(model)

        def judge(llm, evidence, trace):
            return decide(evidence, lambda ev, p: critic.judge_with_llm(llm, ev, p),
                          retriever, args.router, router_llm, trace)
        rows = run(examples, llm, judge, traced=True)

    metrics = critic_metrics(rows)
    metrics["routing"] = routing_metrics(rows)
    print("\n" + json.dumps(metrics, indent=2))

    if args.limit:
        print("\n--limit run: results NOT saved.")
        return
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"{name}.json"
    out_path.write_text(json.dumps({
        "condition": name,
        "provider": provider,
        "model": model,
        "retrieval": mode != "off",
        "retrieval_mode": "corrective" if args.knn else mode,
        "router": "none (no LLM)" if args.knn else args.router,
        "router_model": router_model,
        "case_store": "train",
        "test_file": str(TEST_PATH),
        "total_seconds": round(time.perf_counter() - started, 1),
        "metrics": metrics,
        "predictions": rows,
    }, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()