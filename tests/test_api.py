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
