from fastapi.testclient import TestClient

import shopsense.api.app as api
from tests.test_search import searcher


def test_api_search_health_and_no_llm(monkeypatch):
    s = searcher()
    monkeypatch.setattr(api.HybridIndex, "load", classmethod(lambda cls, **kw: s.index))
    monkeypatch.setattr(api, "default_embedder", lambda: s.embedder)
    monkeypatch.setattr(api, "default_providers", lambda: [])
    with TestClient(api.app) as c:
        assert c.get("/health").json()["products"] == len(s.index.docs)
        r = c.post("/search", json={"query": "bluetooth speaker", "k": 2}).json()
        assert r["results"][0]["uid"] == "c"
        assert c.post("/agent", json={"question": "hi"}).status_code == 503
        assert c.get("/product/nope").status_code == 404
        assert c.get("/").status_code == 200


def test_store_api_widget_and_fixes(monkeypatch):
    s = searcher()
    monkeypatch.setattr(api.HybridIndex, "load", classmethod(lambda cls, **kw: s.index))
    monkeypatch.setattr(api, "default_embedder", lambda: s.embedder)
    monkeypatch.setattr(api, "default_providers", lambda: [])
    for d in s.index.docs:
        d["payload"].setdefault("url", f"https://shop/products/{d['uid']}-handle")
    with TestClient(api.app) as c:
        r = c.get("/v1/boat/search", params={"q": "earbuds 1500 tak"}).json()
        assert r["max_price"] == 1500 and r["results"][0]["uid"] == "b" and all(x["price"] <= 1500 for x in r["results"])
        assert all(x["store"] == "boat" for x in c.get("/v1/boat/search", params={"q": "anc earbuds"}).json()["results"])
        assert c.get("/v1/nope/search", params={"q": "x"}).status_code == 404
        csv_text = c.get("/v1/boat/fixes.csv").text
        assert csv_text.startswith("Handle,Title,Suggested Type") and "a-handle" in csv_text and "d-handle" not in csv_text
        assert "data-store" in c.get("/widget.js").text and c.get("/demo/boat").status_code == 200
        assert c.get("/audit/../x").status_code == 404
