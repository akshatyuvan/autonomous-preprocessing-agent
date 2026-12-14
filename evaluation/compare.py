"""
evaluation/compare.py -- is the difference between two runs on the SAME test rows real?

Environment: LOCAL (Mac).
  python -m evaluation.compare prompted_ollama prompted_rag_ollama
  python -m evaluation.compare --suite adaptive    (all Part D pairs -> evaluation/comparisons/)

McNemar's exact test. Both runs judged the same 100 examples, so compare them
PAIRWISE: rows both got right (or both got wrong) say nothing about which is better.
Only the disagreements count:
  a_only = rows run A got right and run B got wrong
  b_only = rows run B got right and run A got wrong
If the runs were equally good, each disagreement is a coin flip, so
p = two-sided binomial probability of a split at least this lopsided.
"""
from __future__ import annotations

import argparse
import json
from math import comb
from pathlib import Path

RESULTS_DIR = Path("evaluation/results")


def _correct(row: dict) -> bool:
    # Malformed (None) counts as "accept", exactly like the pipeline and the main metrics.
    return (row["prediction"] or "accept") == row["label"]


def mcnemar(rows_a: list[dict], rows_b: list[dict]) -> dict:
    a = {r["id"]: _correct(r) for r in rows_a}
    b = {r["id"]: _correct(r) for r in rows_b}
    if a.keys() != b.keys():
        raise ValueError("runs were not on the same examples; a paired test is meaningless")
    a_only = sum(a[i] and not b[i] for i in a)
    b_only = sum(b[i] and not a[i] for i in a)
    n = a_only + b_only
    k = min(a_only, b_only)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return {"n_examples": len(a), "accuracy_a": round(sum(a.values()) / len(a), 3),
            "accuracy_b": round(sum(b.values()) / len(b), 3),
            "a_only_correct": a_only, "b_only_correct": b_only, "p_value": round(p, 4)}


COMPARISONS_DIR = Path("evaluation/comparisons")  # not results/: MLflow logs every file there
LOCAL_LLM_RUNS = ["prompted_ollama", "prompted_rag_ollama", "finetuned_ollama",
                  "prompted_corrective_always", "prompted_corrective_rule", "prompted_corrective_llm",
                  "finetuned_hybrid_always", "finetuned_corrective_always",
                  "finetuned_corrective_rule", "finetuned_corrective_llm"]


def _load(name: str, results_dir: Path) -> dict:
    return json.loads((results_dir / f"{name}.json").read_text())


def compare_runs(a: str, b: str, results_dir: Path = RESULTS_DIR) -> dict:
    return {"a": a, "b": b, **mcnemar(_load(a, results_dir)["predictions"],
                                       _load(b, results_dir)["predictions"])}


def adaptive_pairs(results_dir: Path = RESULTS_DIR) -> list[tuple[str, str, str]]:
    """(a, b, why) for every Part D comparison. The 'best LLM run' for the kNN control is
    picked by accuracy from the saved files (ties -> first in LOCAL_LLM_RUNS order)."""
    pairs = []
    for router in ("always", "rule", "llm"):
        new = f"prompted_corrective_{router}"
        pairs += [("prompted_ollama", new, "prompted: corrective vs no retrieval"),
                  ("prompted_rag_ollama", new, "prompted: corrective vs plain hybrid")]
    pairs.append(("finetuned_ollama", "finetuned_hybrid_always", "fine-tuned: plain hybrid vs no retrieval (local)"))
    for router in ("always", "rule", "llm"):
        new = f"finetuned_corrective_{router}"
        pairs += [("finetuned_ollama", new, "fine-tuned: corrective vs no retrieval"),
                  ("finetuned_hybrid_always", new, "fine-tuned: corrective vs plain hybrid")]
    pairs += [("prompted_corrective_rule", "prompted_corrective_llm", "prompted: rule vs llm router"),
              ("finetuned_corrective_rule", "finetuned_corrective_llm", "fine-tuned: rule vs llm router")]
    available = [n for n in LOCAL_LLM_RUNS if (results_dir / f"{n}.json").exists()]
    acc = {n: _load(n, results_dir)["metrics"]["accuracy"] for n in available}
    best = max(available, key=lambda n: (acc[n], -available.index(n)))
    best_prompted = max([n for n in available if n.startswith("prompted_corrective")],
                        key=lambda n: (acc[n], -available.index(n)), default=None)
    pairs.append(("knn_corrective", best, "no-LLM kNN control vs the best local LLM run"))
    if best_prompted:
        pairs.append(("knn_corrective", best_prompted, "no-LLM kNN control vs the best prompted corrective run"))
    return pairs


def run_suite(results_dir: Path = RESULTS_DIR, out_dir: Path = COMPARISONS_DIR) -> list[dict]:
    out = [{**compare_runs(a, b, results_dir), "why": why} for a, b, why in adaptive_pairs(results_dir)]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "adaptive_rag.json").write_text(json.dumps(out, indent=2))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired McNemar test between two saved runs.")
    parser.add_argument("run_a", nargs="?")
    parser.add_argument("run_b", nargs="?")
    parser.add_argument("--suite", choices=["adaptive"], default=None)
    args = parser.parse_args()
    if args.suite:
        for c in run_suite():
            print(f"{c['a']:<28} {c['accuracy_a']:<6} vs {c['b']:<28} {c['accuracy_b']:<6} "
                  f"a_only={c['a_only_correct']:<3} b_only={c['b_only_correct']:<3} p={c['p_value']}")
        print(f"\nSaved {COMPARISONS_DIR / 'adaptive_rag.json'}")
        return
    if not (args.run_a and args.run_b):
        parser.error("give two run names, or --suite adaptive")
    print(json.dumps(compare_runs(args.run_a, args.run_b), indent=2))


if __name__ == "__main__":
    main()