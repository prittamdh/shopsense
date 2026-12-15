from shopsense.audit.checks import catalog_checks
from shopsense.audit.report import render, render_index
from shopsense.audit.search_test import keyword_search, search_test
from shopsense.search.filters import parse_price
from tests.test_search import searcher


def prod(uid, title, ptype="", tags=(), desc="", price=999, store="boat", options=None):
    return {"uid": uid, "store": store, "title": title, "product_type": ptype, "tags": list(tags),
            "description": desc, "image": "x.png", "in_stock": True, "min_price": price, "vendor": "v",
            "variants": [{"title": "Black", "price": price, "options": options or {"Color": "Black"}}]}


PRODS = [
    prod("a", "Airdopes 423 ANC wireless earbuds 35dB noise cancellation 50 hours", "TWS", desc="x" * 100),
    prod("b", "Airdopes 141 wireless earbuds 42 hours playback", "", tags=["42 hours"]),
    prod("b2", "Airdopes 141 wireless earbuds 42 hours playback - Deal", ""),
    prod("c", "Stone 350 portable bluetooth speaker 10W", "Speakers", desc="y" * 100),
    prod("g", "Gift card ₹500", ""),
]
ATTRS = {"a": {"category": "tws_earbuds", "anc": True, "battery_hours_total": 50.0},
         "b": {"category": "tws_earbuds", "battery_hours_total": 42.0},
         "b2": {"category": "tws_earbuds", "battery_hours_total": 42.0},
         "c": {"category": "speaker", "output_watts": 10.0}}


def test_catalog_checks_counts_gaps_and_duplicates():
    c = catalog_checks(PRODS, ATTRS, [["b", "b2"], ["x", "y"]])
    assert c["products"] == 4                       # gift card excluded
    assert c["no_category"]["count"] == 2           # b, b2
    assert c["duplicates"] == {**c["duplicates"], "groups": 1, "extra_listings": 1}
    # a: anc + battery only in title; b: 42 hours is in tags -> filterable; c: 10W only in title
    assert c["hidden_specs"]["found_by_ai"] == 5 and c["hidden_specs"]["not_filterable"] == 4
    assert 0 <= c["score"] <= 100


def test_hinglish_price_phrases():
    assert parse_price("bass wale earbuds 1500 tak")[1].max_price == 1500
    q, f = parse_price("calling wali smartwatch 3k ke andar")
    assert f.max_price == 3000 and q == "calling wali smartwatch"
    assert parse_price("earbuds under 2000 tak")[1].max_price == 2000


def test_keyword_baseline_needs_every_term():
    s = searcher()
    payload = {d["uid"]: d["payload"] for d in s.index.docs}
    prods = [prod(u, payload[u]["title"]) for u in payload]
    assert [p["uid"] for p in keyword_search(prods, payload, "airdopes earbuds")] == ["a", "b"]
    assert keyword_search(prods, payload, "earbuds for the gym") == []      # 'gym' matches nothing
    assert [p["uid"] for p in keyword_search(prods, payload, "earbuds under 1500")] == ["b"]


def test_search_test_and_report_render():
    s = searcher()
    prods = [prod(d["uid"], d["payload"]["title"], store=d["payload"]["store"]) for d in s.index.docs]
    r = search_test("boat", prods, s, {"tws_earbuds": 5, "speaker": 5})
    assert r["queries"] > 0 and set(r["summary"]) == {"keyword", "shopsense"}
    audit = {"id": "boat", "name": "boAt", "base_url": "https://x", "date": "2026-12-15",
             "checks": catalog_checks(PRODS, ATTRS, [["b", "b2"]]), "search": r}
    html = render(audit, "https://demo")
    assert "boAt: catalog and search health" in html and "https://demo" in html
    assert "<a href='boat'>boAt</a>" in render_index([audit])
