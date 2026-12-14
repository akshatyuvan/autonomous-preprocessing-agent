"""
vector_store/case_store.py -- a case store that GROWS, but only with verified cases (Part C).

Environment: LOCAL (Mac).
  Review pending cases:  python -m vector_store.case_store review
  Show counts:           python -m vector_store.case_store status

Flow:
  1. After every live pipeline run, each LLM-judged Critic decision is appended to
     data/case_store/pending.jsonl: its evidence, the Critic's verdict, the POLICY label
     (label_from_evidence, or null if no rule applies), run id and timestamp.
  2. `review` shows each pending case; a human approves or rejects it.
  3. A case is promoted to data/case_store/verified.jsonl only if it is approved AND it
     has a policy label. The stored label is ALWAYS the policy label, never the Critic's
     verdict: storing the Critic's own answers would let it learn its own mistakes.

Guards: dedup by SHA-256 of the canonical evidence JSON; any case whose evidence hash
matches a TEST row is refused (no leakage into the eval); every case carries a
`source` field (train | verified).

Stores (config.CASE_STORE):
  train -- exactly the 300 train cases, in memory. The evaluation ALWAYS uses this, so
           new numbers stay comparable with the old ones. verified.jsonl is never read.
  live  -- train + verified, in a persistent Chroma collection under data/case_store/chroma;
           new verified cases are embedded and added incrementally.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import config
from agents.critic_policy import label_from_evidence
from vector_store.retrieval import TRAIN_PATH, load_cases, render_evidence

TEST_PATH = Path("evaluation/data/critic_test.jsonl")
STORES = ("train", "live")
LIVE_COLLECTION = "critic_cases_live"


# ---------------------------------------------------------------- paths (read config at call time)
def store_dir() -> Path:
    return Path(config.CASE_STORE_DIR)


def pending_path() -> Path:
    return store_dir() / "pending.jsonl"


def verified_path() -> Path:
    return store_dir() / "verified.jsonl"


def rejected_path() -> Path:
    return store_dir() / "rejected.jsonl"  # audit trail of what a human turned down


def chroma_path() -> Path:
    return store_dir() / "chroma"


# ---------------------------------------------------------------- hashing
def _plain(value):
    # numpy scalars -> the Python number they hold (np.int64(10) -> 10, not "10");
    # anything else non-JSON (timestamps) -> its string form.
    return value.item() if hasattr(value, "item") else str(value)


def canonical_json(evidence: dict) -> str:
    # Round-trip first so numpy numbers / timestamps from a live run hash the same way
    # as the identical values read back from a .jsonl file.
    plain = json.loads(json.dumps(evidence, default=_plain))
    return json.dumps(plain, sort_keys=True, separators=(",", ":"))


def evidence_hash(evidence: dict) -> str:
    return hashlib.sha256(canonical_json(evidence).encode()).hexdigest()


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        for row in rows:
            f.write(json.dumps(row, default=_plain) + "\n")
    tmp.replace(path)  # atomic: a crash mid-write never leaves half a queue


def _append_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        for row in rows:
            f.write(json.dumps(row, default=_plain) + "\n")


def test_hashes() -> set[str]:
    return {evidence_hash(r["evidence"]) for r in _read_jsonl(TEST_PATH)}


def train_cases() -> list[dict]:
    return [{**c, "source": "train"} for c in load_cases(TRAIN_PATH)]


def verified_cases() -> list[dict]:
    return _read_jsonl(verified_path())


def load_store_cases(store: str) -> list[dict]:
    """The cases a retriever is built from. 'train' never opens verified.jsonl."""
    if store not in STORES:
        raise ValueError(f"CASE_STORE must be one of {STORES}, got {store!r}")
    cases = train_cases()
    if store == "live":
        cases += verified_cases()
    return cases


# ---------------------------------------------------------------- 1. pending queue
def enqueue_from_state(final_state: dict, now: Optional[str] = None) -> int:
    """Append every LLM-judged decision of a finished run to pending.jsonl.
    Returns how many were queued (duplicates and test-set matches are skipped)."""
    run_id = (final_state.get("metadata") or {}).get("session_id")
    traces = [t for v in (final_state.get("critic") or {}).get("verdicts", [])
              for t in v.get("decision_traces") or []]
    return enqueue(traces, run_id, now)


def enqueue(traces: list[dict], run_id: Optional[str], now: Optional[str] = None) -> int:
    now = now or datetime.now(timezone.utc).isoformat()
    blocked = test_hashes()
    known = ({r["evidence_sha"] for r in _read_jsonl(pending_path())}
             | {r["evidence_sha"] for r in verified_cases()}
             | {evidence_hash(c["evidence"]) for c in load_cases(TRAIN_PATH)})
    rows = []
    for t in traces:
        sha = evidence_hash(t["evidence"])
        if sha in blocked or sha in known:
            continue  # a test row must never enter the store; a duplicate adds nothing
        try:
            label, rule, borderline = label_from_evidence(t["evidence"])
        except ValueError:
            label, rule, borderline = None, None, False  # no policy rule: can never be promoted
        rows.append({
            "evidence_sha": sha, "run_id": run_id, "timestamp": now,
            "decision_id": t.get("decision_id"), "evidence": t["evidence"],
            "critic_verdict": t.get("verdict"),
            "policy_label": label, "policy_rule": rule, "borderline": borderline,
            "routed": t.get("routed"), "n_cases": t.get("n_cases"), "llm_calls": t.get("llm_calls"),
        })
        known.add(sha)
    _append_jsonl(pending_path(), rows)
    return len(rows)


# ---------------------------------------------------------------- 2. promotion
def to_verified_case(pending: dict, approved_at: str) -> dict:
    """The stored case. label / label_rule come from the POLICY only."""
    ev = pending["evidence"]
    return {
        "id": f"v_{pending['evidence_sha'][:16]}",
        "source": "verified",
        "scenario": "live",
        "issue_type": (ev.get("issue") or {}).get("type"),
        "strategy": ev.get("strategy"),
        "label": pending["policy_label"],
        "borderline": pending["borderline"],
        "label_rule": pending["policy_rule"],
        "evidence": ev,
        "evidence_sha": pending["evidence_sha"],
        "run_id": pending["run_id"],
        "approved_at": approved_at,
    }


def promote(pending: dict, approved: bool, now: Optional[str] = None) -> tuple[bool, str]:
    """Returns (promoted?, why). Only approval + an existing policy label promotes."""
    now = now or datetime.now(timezone.utc).isoformat()
    if not approved:
        return False, "rejected by reviewer"
    if pending.get("policy_label") not in ("accept", "reject"):
        return False, "no policy label: the Critic's verdict alone never promotes a case"
    sha = evidence_hash(pending["evidence"])
    if sha != pending["evidence_sha"]:
        return False, "evidence was modified after queueing"
    if sha in test_hashes():
        return False, "matches a test-set row"
    if sha in {c["evidence_sha"] for c in verified_cases()} or \
            sha in {evidence_hash(c["evidence"]) for c in load_cases(TRAIN_PATH)}:
        return False, "duplicate of a stored case"
    case = to_verified_case(pending, now)
    _append_jsonl(verified_path(), [case])
    _add_to_live_collection([case])
    return True, "promoted"


_LIVE_ADDERS: list[Callable[[list[dict]], None]] = []  # live retrievers in this process


def _add_to_live_collection(cases: list[dict]) -> None:
    """Embed only the new case(s) into the persistent store. If no live retriever is
    open, the next open_live_retriever() adds whatever is missing (also incremental)."""
    for add in _LIVE_ADDERS:
        add(cases)


def open_live_collection():
    import chromadb
    from chromadb.config import Settings
    client = chromadb.PersistentClient(path=str(chroma_path()),
                                       settings=Settings(anonymized_telemetry=False))
    return client.get_or_create_collection(LIVE_COLLECTION)


def open_retriever(cls, store: str, embedder, **kwargs):
    """Build `cls` (HybridRetriever / CorrectiveRetriever) over a store.
    train: fresh in-memory, rebuilt every time (frozen, eval-comparable).
    live:  persistent collection; only missing ids get embedded."""
    cases = load_store_cases(store)
    if store == "train":
        return cls(cases, embedder, **kwargs)
    retriever = cls(cases, embedder, collection=open_live_collection(), **kwargs)
    _LIVE_ADDERS.append(retriever.add_cases)
    return retriever


def review(input_fn: Callable[[str], str] = input, print_fn: Callable[..., Any] = print) -> dict:
    """Interactive review. a = approve, r = reject, s = skip (stays pending), q = quit."""
    pending = _read_jsonl(pending_path())
    remaining, counts = [], {"promoted": 0, "rejected": 0, "skipped": 0, "refused": 0}
    quit_now = False
    for i, row in enumerate(pending, start=1):
        if quit_now:
            remaining.append(row)
            continue
        ev = row["evidence"]
        print_fn(f"\n[{i}/{len(pending)}] run {row['run_id']}  decision {row['decision_id']}")
        print_fn(f"  {render_evidence(ev)}")
        print_fn(f"  Critic verdict: {row['critic_verdict']}")
        if row["policy_label"] is None:
            print_fn("  Policy: no rule applies -> cannot be promoted")
        else:
            agrees = "agrees" if row["critic_verdict"] == row["policy_label"] else "DISAGREES"
            print_fn(f"  Policy label:   {row['policy_label']} ({row['policy_rule']}); Critic {agrees}")
            print_fn("  If approved, the POLICY label is stored, never the Critic's verdict.")
        answer = input_fn("  [a]pprove / [r]eject / [s]kip / [q]uit: ").strip().lower()[:1]
        if answer == "q":
            quit_now = True
            remaining.append(row)
            continue
        if answer not in ("a", "r"):
            counts["skipped"] += 1
            remaining.append(row)
            continue
        promoted, why = promote(row, approved=answer == "a")
        if promoted:
            counts["promoted"] += 1
        else:
            counts["rejected" if answer == "r" else "refused"] += 1
            _append_jsonl(rejected_path(), [{**row, "rejected_because": why}])
        print_fn(f"  -> {why}")
    _write_jsonl(pending_path(), remaining)
    print_fn(f"\n{counts}")
    return counts


def status() -> dict:
    return {"pending": len(_read_jsonl(pending_path())), "verified": len(verified_cases()),
            "rejected": len(_read_jsonl(rejected_path())), "train": len(load_cases(TRAIN_PATH)),
            "dir": str(store_dir())}


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Review and inspect the Critic case store.")
    parser.add_argument("command", choices=["review", "status"])
    args = parser.parse_args(argv)
    if args.command == "review":
        review()
    else:
        print(json.dumps(status(), indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
