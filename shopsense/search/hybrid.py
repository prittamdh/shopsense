"""Hybrid retrieval: dense (Qdrant) + sparse (BM25), fused with Reciprocal Rank Fusion."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from shopsense.search.embed import Embedder
from shopsense.search.filters import SearchFilters, parse_price
from shopsense.search.index import COLLECTION, HybridIndex, tokenize

RRF_K = 60


@dataclass
class Hit:
    uid: str
    score: float
    payload: dict
    ranks: dict = field(default_factory=dict)  # {"dense": 3, "bm25": 1}: why it was retrieved
    other_listings: list[dict] = field(default_factory=list)  # same product, other channel/colour pages


def rrf(rankings: dict[str, list[str]], k: int = RRF_K,
        weights: dict[str, float] | None = None) -> list[tuple[str, float, dict]]:
    scores: dict[str, float] = {}
    ranks: dict[str, dict] = {}
    for name, uids in rankings.items():
        w = (weights or {}).get(name, 1.0)
        for r, uid in enumerate(uids, 1):
            scores[uid] = scores.get(uid, 0.0) + w / (k + r)
            ranks.setdefault(uid, {})[name] = r
    return sorted(((u, s, ranks[u]) for u, s in scores.items()), key=lambda x: -x[1])


class CrossEncoderReranker:
    """Re-scores (query, product text) pairs jointly with a small cross-encoder (fastembed, CPU)."""

    def __init__(self, model: str | None = None):
        import os
        from fastembed.rerank.cross_encoder import TextCrossEncoder
        self.name = model or os.getenv("RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
        self.model = TextCrossEncoder(self.name, cache_dir=os.getenv("FASTEMBED_CACHE", ".cache/fastembed"))

    def scores(self, query: str, texts: list[str]) -> list[float]:
        return list(self.model.rerank(query, texts))


class Searcher:
    def __init__(self, index: HybridIndex, embedder: Embedder, weights: dict[str, float] | None = None,
                 reranker: CrossEncoderReranker | None = None):
        self.index, self.embedder = index, embedder
        self.weights = weights or {"bm25": 1.0, "dense": 1.0}
        self.reranker = reranker

    def dense(self, query: str, filters: SearchFilters, n: int) -> list[str]:
        vec = np.asarray(self.embedder.embed_query(query), dtype=np.float32).tolist()
        res = self.index.client.query_points(COLLECTION, query=vec, query_filter=filters.to_qdrant(),
                                             limit=n, with_payload=["uid"])
        return [p.payload["uid"] for p in res.points]

    def sparse(self, query: str, filters: SearchFilters, n: int) -> list[str]:
        scores = self.index.bm25.get_scores(tokenize(query))
        order = np.argsort(-scores)
        out = []
        for i in order:
            if scores[i] <= 0 or len(out) >= n:
                break
            d = self.index.docs[i]
            if filters.matches(d["payload"]):
                out.append(d["uid"])
        return out

    def search(self, query: str, filters: SearchFilters | None = None, k: int = 10,
               mode: str = "hybrid", candidates: int = 50, collapse: bool = True,
               rerank_top: int = 30) -> list[Hit]:
        """mode: hybrid | dense | bm25 | rerank (hybrid, then cross-encoder over the top candidates).
        Price phrases in the query become filters if none given."""
        if filters is None:
            query, filters = parse_price(query)
        rankings = {}
        if mode in ("hybrid", "dense", "rerank"):
            rankings["dense"] = self.dense(query, filters, candidates)
        if mode in ("hybrid", "bm25", "rerank"):
            rankings["bm25"] = self.sparse(query, filters, candidates)
        fused = rrf(rankings, weights=self.weights)
        if mode == "rerank":
            if self.reranker is None:
                raise ValueError("rerank mode needs a reranker")
            top = fused[:rerank_top]
            ce = self.reranker.scores(query, [self.index.by_uid[u]["text"][:1000] for u, _, _ in top])
            fused = [(u, float(c), {**r, "rerank": i}) for i, ((u, _, r), c) in
                     enumerate(sorted(zip(top, ce), key=lambda x: -x[1]), 1)]
        hits: list[Hit] = []
        seen_groups: set[int] = set()
        for u, s, r in fused:
            g = self.index.group_of.get(u) if collapse else None
            if g is not None:
                if g in seen_groups:
                    continue
                seen_groups.add(g)
            hit = Hit(u, s, self.index.by_uid[u]["payload"], r)
            if g is not None:
                hit.other_listings = [self.index.by_uid[o]["payload"] for o in self.index.groups[g] if o != u]
            hits.append(hit)
            if len(hits) == k:
                break
        return hits
