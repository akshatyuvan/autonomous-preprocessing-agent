"""
vector_store/retrieval.py -- hybrid retrieval of labelled past Critic cases (Step 6).

Store: the 300 TRAIN examples only. Test rows never enter it, so no leakage.
Two retrievers over the same documents:
  - dense:  ChromaDB nearest neighbours on sentence embeddings (overall similarity)
  - sparse: BM25 on tokens (exact matches, e.g. strategy names like "drop_rows_missing")
Fused with Reciprocal Rank Fusion:  score(doc) = sum over retrievers of 1 / (k + rank).
RRF uses RANKS, not raw scores, so an embedding distance and a BM25 score -- which
live on different scales -- never have to be normalised against each other.
"""
from __future__ import annotations

import json
import math
import re
import uuid
from collections import Counter
from pathlib import Path
from typing import Callable, Optional, Sequence

Embedder = Callable[[list[str]], list[list[float]]]

TRAIN_PATH = Path("evaluation/data/critic_train.jsonl")
RRF_K = 60  # the constant from the original RRF paper; damps the gap between ranks 1 and 2
_TOKEN = re.compile(r"[a-z0-9_]+")  # keeps underscores, so "drop_rows_missing" is ONE token


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def render_evidence(evidence: dict) -> str:
    """Flat text used by BOTH retrievers. The same function renders stored cases
    and queries, so both sides are written exactly the same way."""
    issue = evidence.get("issue") or {}
    parts = [f"strategy {evidence.get('strategy')}",
             f"issue {issue.get('type')} severity {issue.get('severity')}"]
    for side in ("before", "after"):
        stats = evidence.get(side) or {}
        parts.append(side + " " + " ".join(f"{k} {v}" for k, v in stats.items()))
    change = evidence.get("change") or {}
    parts.append("change " + " ".join(f"{k} {v}" for k, v in change.items()))
    return " | ".join(parts)


def render_case(example: dict) -> str:
    """What the Critic is SHOWN for a retrieved case: the situation, the correct
    verdict, and the rule that decided it (with its numbers worked out)."""
    return f"{render_evidence(example['evidence'])} | verdict {example['label']} | {example['label_rule']}"


def load_cases(path: Path = TRAIN_PATH) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def default_embedder() -> Embedder:
    """all-MiniLM-L6-v2 via ONNX, bundled with chromadb. Downloads ~80 MB on first use."""
    from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
    ef = DefaultEmbeddingFunction()
    return lambda texts: [[float(x) for x in vector] for vector in ef(texts)]


class BM25:
    """Okapi BM25, written out so every term can be explained.

    score(doc, query) = sum over query terms t of
        idf(t) * f(t,doc) * (k1 + 1) / (f(t,doc) + k1 * (1 - b + b * len(doc) / avg_len))
    k1 caps how much repeating a term helps (term-frequency saturation);
    b controls how much long documents are penalised (length normalisation).
    """

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.doc_len = [len(d) for d in docs]
        self.avg_len = sum(self.doc_len) / len(docs)
        self.tf = [Counter(d) for d in docs]
        n = len(docs)
        df = Counter(term for d in docs for term in set(d))
        # Rare terms weigh more. The +1 inside the log keeps idf positive even for
        # terms in more than half the documents (classic BM25 idf can go negative).
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def scores(self, query: list[str]) -> list[float]:
        out = []
        for tf, length in zip(self.tf, self.doc_len):
            score = 0.0
            for term in query:
                f = tf.get(term, 0)
                if f:
                    norm = self.k1 * (1 - self.b + self.b * length / self.avg_len)
                    score += self.idf[term] * f * (self.k1 + 1) / (f + norm)
            out.append(score)
        return out


def reciprocal_rank_fusion(rankings: Sequence[Sequence[str]], k: int = RRF_K) -> list[str]:
    """Fuse ranked id lists. A document ranked well by BOTH retrievers beats one
    ranked first by only one of them. Ties break by id, so the order is deterministic."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda d: (-scores[d], d))


class HybridRetriever:
    def __init__(self, cases: list[dict], embedder: Embedder, candidates: int = 20, collection=None):
        """collection=None: a fresh in-memory store (evaluation: rebuilt each run, frozen).
        collection given (the live persistent store): only ids it lacks are embedded and
        added, so new verified cases are added incrementally instead of rebuilding."""
        self.ids = [c["id"] for c in cases]
        self.case_text = {c["id"]: render_case(c) for c in cases}
        self.embedder = embedder
        self.candidates = min(candidates, len(cases))  # each retriever's shortlist size

        # Index the evidence WITHOUT the label: queries never have a label.
        texts = [render_evidence(c["evidence"]) for c in cases]
        self.bm25 = BM25([tokenize(t) for t in texts])

        if collection is None:
            import chromadb
            from chromadb.config import Settings
            client = chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))
            # Unique name: in-memory clients in one process can share storage.
            collection = client.create_collection(name=f"critic_cases_{uuid.uuid4().hex[:8]}")
        self.collection = collection
        present = set(collection.get(ids=self.ids)["ids"]) if self.ids else set()
        missing = [(i, t) for i, t in zip(self.ids, texts) if i not in present]
        if missing:
            # We pass vectors ourselves instead of a Chroma embedding function: simpler,
            # stable across Chroma versions, and tests can inject a fake embedder.
            new_ids, new_texts = [i for i, _ in missing], [t for _, t in missing]
            self.collection.add(ids=new_ids, embeddings=embedder(new_texts), documents=new_texts)
        self._known = set(self.ids)

    def add_cases(self, cases: list[dict]) -> None:
        """Incremental add (a newly verified case): embed only the new ones, refresh BM25."""
        new = [c for c in cases if c["id"] not in self._known]
        if not new:
            return
        texts = [render_evidence(c["evidence"]) for c in new]
        self.collection.add(ids=[c["id"] for c in new], embeddings=self.embedder(texts), documents=texts)
        for c in new:
            self.ids.append(c["id"])
            self.case_text[c["id"]] = render_case(c)
            self._known.add(c["id"])
        # BM25's idf depends on the whole corpus, so it is rebuilt (cheap: pure Python, no embedding).
        by_id = {c["id"]: c for c in new}
        all_texts = [self.collection.get(ids=[i])["documents"][0] if i not in by_id
                     else render_evidence(by_id[i]["evidence"]) for i in self.ids]
        self.bm25 = BM25([tokenize(t) for t in all_texts])

    def dense_ranking(self, text: str) -> list[str]:
        # A persistent collection may hold more ids than this retriever was given
        # (e.g. the eval must never see verified cases): keep only known ids.
        # When the collection is exactly this store, ask for `candidates` like Step 6 did
        # (HNSW results can depend on n_results, so the measured behaviour is kept).
        count = self.collection.count()
        n = self.candidates if count == len(self._known) else count
        result = self.collection.query(query_embeddings=self.embedder([text]), n_results=n)
        return [i for i in result["ids"][0] if i in self._known][: self.candidates]

    def sparse_ranking(self, text: str) -> list[str]:
        scores = self.bm25.scores(tokenize(text))
        order = sorted(range(len(self.ids)), key=lambda i: (-scores[i], self.ids[i]))
        return [self.ids[i] for i in order[: self.candidates]]

    def search(self, evidence: dict, top_k: int = 4) -> list[str]:
        """Ids of the top_k fused results."""
        text = render_evidence(evidence)
        return reciprocal_rank_fusion([self.dense_ranking(text), self.sparse_ranking(text)])[:top_k]

    def retrieve(self, evidence: dict, top_k: int = 4) -> list[str]:
        """Case texts for the Critic prompt."""
        return [self.case_text[i] for i in self.search(evidence, top_k)]

# ---------------------------------------------------------------- corrective retrieval (Part A)
# Which tolerance scales each relevance feature. Shares live in [0, 1], |skew| does not,
# so one shared tolerance would make one of them meaningless.
SHARE_FEATURES = {"missing_share", "affected_share"}
SKEW_FEATURES = {"abs_skew"}
EXACT_FEATURES = {"fill_in_range"}  # a flag, not a distance: must match exactly

# Chosen ONLY by leave-one-out on the 300 train cases (python -m vector_store.tune_tolerance,
# full grid + method in evaluation/results/tolerance_loo.json): score = agree - disagree
# over shown cases; smallest tolerance within 1% of the best score. Never tuned on test.
SHARE_TOL = 0.15
SKEW_TOL = 0.5
MAX_CASES = 3


def scaled_distance(query: dict, case: dict, share_tol: float, skew_tol: float) -> float:
    """Max over features of |gap| / that feature's tolerance; inf if a flag differs.
    <= 1 means 'within tolerance on every number the policy could read'."""
    worst = 0.0
    for name, q in query.items():
        c = case.get(name)
        if name in EXACT_FEATURES:
            if q != c:
                return math.inf
            continue
        tol = share_tol if name in SHARE_FEATURES else skew_tol if name in SKEW_FEATURES else None
        if tol is None or c is None:
            return math.inf  # unknown feature: refuse rather than guess its scale
        gap = abs(q - c)
        worst = max(worst, gap / tol if tol > 0 else (0.0 if gap == 0 else math.inf))
    return worst


class CorrectiveRetriever(HybridRetriever):
    """
    Hybrid search proposes, a label-blind grader disposes.
    1. Fuse dense + BM25 over the WHOLE store (or the first `pool` fused ids).
    2. Keep only cases with the same strategy AND issue type as the query.
    3. Keep those whose relevance features are within tolerance (scaled distance <= 1),
       sorted by that distance (ties keep the RRF order); return at most max_cases.
    An empty result is allowed and means "no relevant precedent": the Critic then gets
    exactly the no-retrieval prompt.

    Label- and threshold-blind by construction: the grader reads only each case's
    EVIDENCE through relevance_features(), never label / label_rule / policy limits.
    Text similarity alone could hand the model a case from the other side of a
    threshold, which is the failure we measured.
    """

    def __init__(self, cases: list[dict], embedder: Embedder, share_tol: float = SHARE_TOL,
                 skew_tol: float = SKEW_TOL, max_cases: int = MAX_CASES, pool: Optional[int] = None,
                 collection=None):
        # candidates = whole store: each retriever ranks everything, so the filter
        # can reach a relevant case that text similarity ranked low.
        super().__init__(cases, embedder, candidates=len(cases), collection=collection)
        self.share_tol, self.skew_tol = share_tol, skew_tol
        self.max_cases, self.pool = max_cases, pool
        # Grading metadata, computed from evidence only (deliberately no label here).
        self.meta = {c["id"]: _grading_key(c["evidence"]) for c in cases}

    def add_cases(self, cases: list[dict]) -> None:
        super().add_cases(cases)
        self.candidates = len(self.ids)  # still rank the whole (now larger) store
        self.meta.update({c["id"]: _grading_key(c["evidence"]) for c in cases})

    def fused_ranking(self, text: str) -> list[str]:
        fused = reciprocal_rank_fusion([self.dense_ranking(text), self.sparse_ranking(text)])
        return fused if self.pool is None else fused[: self.pool]

    def grade(self, evidence: dict, fused_ids: Sequence[str], share_tol: float, skew_tol: float,
              exclude: Sequence[str] = ()) -> list[tuple[str, float]]:
        """ALL relevant (id, scaled distance) pairs, best first. Split out so the
        tolerance search can re-grade one cached ranking at many grid points."""
        query = _grading_key(evidence)
        if query is None:
            return []  # strategy with no policy rule: no basis for relevance
        strategy, issue_type, features = query
        kept = []
        for rank, case_id in enumerate(fused_ids):
            meta = self.meta.get(case_id)
            if case_id in exclude or meta is None or meta[0] != strategy or meta[1] != issue_type:
                continue
            dist = scaled_distance(features, meta[2], share_tol, skew_tol)
            if dist <= 1.0:
                kept.append((rank, dist, case_id))
        kept.sort(key=lambda t: (t[1], t[0]))  # by distance; ties keep the fused (RRF) order
        return [(case_id, dist) for _, dist, case_id in kept]

    def search(self, evidence: dict, query_text: Optional[str] = None,
               exclude: Sequence[str] = ()) -> list[str]:
        """Ids of at most max_cases relevant cases (possibly none). query_text lets an
        agent phrase its own search; relevance is still graded on the real evidence."""
        fused = self.fused_ranking(query_text if query_text is not None else render_evidence(evidence))
        graded = self.grade(evidence, fused, self.share_tol, self.skew_tol, exclude)
        return [case_id for case_id, _ in graded[: self.max_cases]]

    def retrieve(self, evidence: dict, query_text: Optional[str] = None) -> list[str]:
        """Case texts for the Critic prompt; [] means 'prompt as if retrieval were off'."""
        return [self.case_text[i] for i in self.search(evidence, query_text)]


def _grading_key(evidence: dict) -> Optional[tuple[str, Optional[str], dict]]:
    """(strategy, issue type, relevance features), or None if the policy has no rule."""
    from agents.critic_policy import relevance_features
    try:
        features = relevance_features(evidence)
    except ValueError:
        return None
    return evidence.get("strategy"), (evidence.get("issue") or {}).get("type"), features
