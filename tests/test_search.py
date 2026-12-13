import numpy as np
from qdrant_client import QdrantClient

from shopsense.search.embed import HashEmbedder
from shopsense.search.filters import SearchFilters, parse_price
from shopsense.search.hybrid import Searcher, rrf
from shopsense.search.index import HybridIndex


def doc(uid, text, price, category, anc=None, store="boat", in_stock=True):
    return {"uid": uid, "text": text, "payload": {
        "uid": uid, "store": store, "title": text, "price": price, "category": category,
        "in_stock": in_stock, "anc": anc, "bt_calling": None, "battery_hours_total": None, "output_watts": None}}


DOCS = [
    doc("a", "Airdopes 423 ANC wireless earbuds 35dB noise cancellation 50 hours", 1999, "tws_earbuds", True),
    doc("b", "Airdopes 141 wireless earbuds 42 hours playback", 1099, "tws_earbuds", False),
    doc("c", "Stone 350 portable bluetooth speaker 10W", 1499, "speaker"),
    doc("d", "Noise Buds ANC earbuds hybrid noise cancellation", 3499, "tws_earbuds", True, "noise"),
    doc("e", "Rockerz 550 headphones out of stock", 1799, "headphones", in_stock=False),
]


def searcher():
    emb = HashEmbedder(256)
    vecs = emb.embed_docs([d["text"] for d in DOCS])
    return Searcher(HybridIndex(DOCS, vecs, client=QdrantClient(":memory:")), emb)


def test_parse_price_variants():
    assert parse_price("anc earbuds under ₹3,000")[1].max_price == 3000
    assert parse_price("speaker below 2k")[1].max_price == 2000
    q, f = parse_price("earbuds between 1000 and 2500 for gym")
    assert (f.min_price, f.max_price) == (1000, 2500) and q == "earbuds for gym"


def test_rrf_rewards_agreement():
    fused = rrf({"dense": ["x", "y"], "bm25": ["y", "z"]})
    assert fused[0][0] == "y" and fused[0][2] == {"dense": 2, "bm25": 1}


def test_filters_apply_to_both_retrievers():
    s = searcher()
    hits = s.search("anc noise cancellation earbuds under 3000")
    assert hits and all(h.payload["price"] <= 3000 for h in hits)
    assert hits[0].uid == "a"
    only_anc = s.search("earbuds", filters=SearchFilters(anc=True, categories=["tws_earbuds"]))
    assert {h.uid for h in only_anc} == {"a", "d"}


def test_out_of_stock_hidden_by_default():
    s = searcher()
    assert "e" not in {h.uid for h in s.search("rockerz headphones")}
    assert "e" in {h.uid for h in s.search("rockerz headphones", filters=SearchFilters(in_stock_only=False))}


def test_modes():
    s = searcher()
    for mode in ("dense", "bm25", "hybrid"):
        assert s.search("bluetooth speaker", mode=mode)[0].uid == "c"


def test_collapse_groups_shows_product_once():
    s = searcher()
    s.index.set_groups([["a", "d"]])  # pretend both ANC earbuds are one product
    hits = s.search("anc earbuds", filters=SearchFilters(anc=True))
    assert len(hits) == 1 and hits[0].other_listings[0]["uid"] in {"a", "d"}
    assert len(s.search("anc earbuds", filters=SearchFilters(anc=True), collapse=False)) == 2


def test_weighted_rrf_and_rerank_mode():
    fused = rrf({"dense": ["x", "y"], "bm25": ["y", "x"]}, weights={"bm25": 2.0, "dense": 1.0})
    assert fused[0][0] == "y"
    s = searcher()

    class LengthReranker:  # prefers shorter texts, just to prove the order comes from the reranker
        def scores(self, query, texts):
            return [-len(t) for t in texts]
    s.reranker = LengthReranker()
    hits = s.search("earbuds", mode="rerank", filters=SearchFilters())
    texts = [s.index.by_uid[h.uid]["text"] for h in hits]
    assert texts == sorted(texts, key=len) and "rerank" in hits[0].ranks
