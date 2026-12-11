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


def rrf(rankings: dict[str, list[str]], k: int = RRF_K) -> list[tuple[str, float, dict]]:
    scores: dict[str, float] = {}
    ranks: dict[str, dict] = {}
    for name, uids in rankings.items():
        for r, uid in enumerate(uids, 1):
            scores[uid] = scores.get(uid, 0.0) + 1.0 / (k + r)
            ranks.setdefault(uid, {})[name] = r
    return sorted(((u, s, ranks[u]) for u, s in scores.items()), key=lambda x: -x[1])


class Searcher:
    def __init__(self, index: HybridIndex, embedder: Embedder):
        self.index, self.embedder = index, embedder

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
               mode: str = "hybrid", candidates: int = 50, collapse: bool = True) -> list[Hit]:
        """mode: hybrid | dense | bm25. Price phrases in the query become filters if none given."""
        if filters is None:
            query, filters = parse_price(query)
        rankings = {}
        if mode in ("hybrid", "dense"):
            rankings["dense"] = self.dense(query, filters, candidates)
        if mode in ("hybrid", "bm25"):
            rankings["bm25"] = self.sparse(query, filters, candidates)
        hits: list[Hit] = []
        seen_groups: set[int] = set()
        for u, s, r in rrf(rankings):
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
