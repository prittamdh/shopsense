from shopsense.evals import satisfies


def test_satisfies_constraints():
    p = {"title": "Airdopes 423 ANC", "summary": "TWS earbuds", "category": "tws_earbuds", "anc": True,
         "price": 1999, "battery_hours_total": 50}
    assert satisfies(p, {"category": ["tws_earbuds"], "anc": True, "max_price": 3000, "min_battery_hours": 50})
    assert not satisfies(p, {"max_price": 1500})
    assert not satisfies(p, {"min_output_watts": 10})
    assert satisfies(p, {"text": "anc|gaming"})


def test_understand_maps_llm_output_and_falls_back():
    import json
    from shopsense.llm import LLM
    from shopsense.search.understand import understand

    class P:
        name, model = "p", "p"
        def __init__(self, reply): self.reply = reply
        def complete_json(self, s, q): return json.dumps(self.reply)

    q, f = understand("noise cancelling buds under 2k", LLM([P({"query": "noise cancelling earbuds",
        "filters": {"categories": ["tws_earbuds", "toaster"], "anc": True, "max_price": 2000}})], cache_dir=None))
    assert q == "noise cancelling earbuds" and f.categories == ["tws_earbuds"] and f.anc and f.max_price == 2000
    q, f = understand("speaker under 1500", LLM([P({"filters": {"max_price": "lots"}})], cache_dir=None))
    assert f.max_price == 1500  # invalid LLM output -> rule-based fallback
