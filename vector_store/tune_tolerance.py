"""
vector_store/tune_tolerance.py -- choose CorrectiveRetriever's tolerances by
leave-one-out on the 300 TRAIN cases only. The test set is never read here.

Environment: LOCAL (Mac).   Run:  python -m vector_store.tune_tolerance

For each train case q: search the store with q removed, at every grid point.
  agree    = shown cases whose label equals q's label   (consistent precedent)
  disagree = shown cases whose label differs            (misleading precedent)
  score    = agree - disagree; an empty result scores 0, so showing nothing is
             never punished but showing a wrong-side case is.
Labels are used ONLY to score a tolerance on train, never inside the retriever.
Pick: max score, then higher coverage, then smaller share_tol, then smaller skew_tol --
applied to every grid point within PLATEAU of the best score. Why: the score flattens
above share_tol ~0.15 and its raw argmax drifts to the grid edge (0.5 share = cases 50
points apart counted as "relevant"), so the smallest near-best tolerance is chosen.
The raw argmax is saved too, so this rule stays visible.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

from vector_store.retrieval import (
    CorrectiveRetriever, Embedder, TRAIN_PATH, default_embedder, load_cases, render_evidence,
)

SHARE_GRID = [0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30, 0.50]
SKEW_GRID = [0.05, 0.10, 0.20, 0.30, 0.50, 0.75, 1.00, 1.50, 2.00]
PLATEAU = 0.01  # within 1% of the best LOO score counts as equally good
# Not in evaluation/results/: that folder holds only eval runs (MLflow logs each one).
OUT_PATH = Path("evaluation/tuning/tolerance_loo.json")


def evaluate_grid(cases: list[dict], embedder: Embedder, max_cases: int = 3,
                  pool: Optional[int] = None) -> dict:
    # Tolerances are re-set per grid point; the fused ranking does not depend on them.
    r = CorrectiveRetriever(cases, embedder, share_tol=1.0, skew_tol=1.0,
                            max_cases=max_cases, pool=pool)
    label = {c["id"]: c["label"] for c in cases}
    # One dense + BM25 search per case, reused at every grid point.
    fused = {c["id"]: r.fused_ranking(render_evidence(c["evidence"])) for c in cases}

    grid = []
    for share_tol in SHARE_GRID:
        for skew_tol in SKEW_GRID:
            agree = disagree = covered = short = 0
            for c in cases:
                graded = r.grade(c["evidence"], fused[c["id"]], share_tol, skew_tol, exclude=[c["id"]])
                shown = [i for i, _ in graded[:max_cases]]
                agree += sum(label[i] == c["label"] for i in shown)
                disagree += sum(label[i] != c["label"] for i in shown)
                covered += bool(shown)
                short += len(graded) < max_cases  # fewer than max_cases survived the filter
            grid.append({"share_tol": share_tol, "skew_tol": skew_tol,
                         "score": agree - disagree, "agree": agree, "disagree": disagree,
                         "coverage": round(covered / len(cases), 4),
                         "fewer_than_max_share": round(short / len(cases), 4)})

    rank = lambda g: (g["coverage"], -g["share_tol"], -g["skew_tol"])
    raw_best = max(grid, key=lambda g: (g["score"], *rank(g)))
    near_best = [g for g in grid if g["score"] >= (1 - PLATEAU) * raw_best["score"]]
    chosen = max(near_best, key=rank)
    return {"method": "leave-one-out on train; score = agree - disagree over shown cases; "
                      f"among grid points with score >= {1 - PLATEAU:.2f} * best: higher coverage, "
                      "then smaller share_tol, then smaller skew_tol",
            "n_queries": len(cases), "max_cases": max_cases,
            "pool": "full fused ranking" if pool is None else pool,
            "share_grid": SHARE_GRID, "skew_grid": SKEW_GRID,
            "chosen": chosen, "raw_argmax": raw_best, "grid": grid}


def main() -> None:
    start = time.time()
    result = evaluate_grid(load_cases(TRAIN_PATH), default_embedder())
    result["wall_seconds"] = round(time.time() - start, 1)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(result, indent=2))
    print(json.dumps(result["chosen"], indent=2))


if __name__ == "__main__":
    main()
