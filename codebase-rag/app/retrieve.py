"""Hybrid retrieval: BM25 + dense -> reciprocal rank fusion -> optional cross-encoder rerank."""
import os

import numpy as np

from .chunker import tokenize

STOP = set("the a an of to in is are how what where which does do and or for on with this that it be by as from "
           "code function file class method used use work works handled handle".split())
_reranker = None


def _top(scores, n):
    idx = np.argsort(-scores)[:n]
    return [int(i) for i in idx if scores[i] > 0]


def rrf(rankings, k=60):
    fused = {}
    for r in rankings:
        for rank, i in enumerate(r):
            fused[i] = fused.get(i, 0) + 1 / (k + rank + 1)
    return sorted(fused, key=fused.get, reverse=True)


def _rerank(query, idx, ids):
    global _reranker
    if os.getenv("RERANK") != "1":
        return ids
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        _reranker = CrossEncoder(os.getenv("RERANK_MODEL", "BAAI/bge-reranker-base"))
    scores = _reranker.predict([(query, idx.chunks[i]["text"]) for i in ids])
    return [i for _, i in sorted(zip(scores, ids), reverse=True)]


def search(idx, query, k=6, mode="hybrid", embedder=None, pool=30):
    """mode: bm25 | dense | hybrid. Returns (hits, confident)."""
    rankings, dense_max = [], 0.0
    if mode in ("bm25", "hybrid"):
        rankings.append(_top(idx.bm25.get_scores(tokenize(query)), pool))
    if mode in ("dense", "hybrid") and idx.emb is not None and embedder:
        sims = idx.emb @ embedder([query], query=True)[0]
        dense_max = float(sims.max())
        rankings.append([int(i) for i in np.argsort(-sims)[:pool]])
    if not rankings:
        rankings.append(_top(idx.bm25.get_scores(tokenize(query)), pool))
    fused = rrf(rankings)[:pool]
    ids = _rerank(query, idx, fused)[:k]
    hits = [dict(idx.chunks[i], id=i) for i in ids]
    # Refusal heuristic: do the top chunks cover the query's content words, or is dense similarity high?
    q = {t for t in tokenize(query) if t not in STOP}
    cover = max((len(q & set(idx.tokens[i])) / len(q) for i in ids[:3]), default=0) if q else 0
    confident = bool(hits) and (cover >= 0.5 or dense_max >= 0.55)
    return hits, confident
