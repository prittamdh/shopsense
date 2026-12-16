import json

from shopsense.extract.extractor import extract_batch, input_hash
from shopsense.extract.schema import Attributes
from shopsense.llm import LLM


def product(uid, title="Airdopes 141"):
    return {"uid": uid, "title": title, "product_type": "TWS", "tags": [], "description": "42H playback",
            "variants": [{"options": {"Color": "Black"}}]}


class FakeProvider:
    """Answers each prompt from a script; records prompts it saw."""
    name, model = "fake", "fake-1"

    def __init__(self, responder):
        self.responder, self.prompts = responder, []

    def complete_json(self, system, prompt):
        self.prompts.append(prompt)
        return json.dumps(self.responder(json.loads(prompt)))


GOOD = {"category": "tws_earbuds", "battery_hours_total": 42, "bluetooth_version": "v5.3",
        "ip_rating": "ipx 4", "summary": "TWS earbuds with 42 hours playback."}


def test_valid_batch_and_normalizers():
    llm = LLM([FakeProvider(lambda items: {"items": [{"uid": i["uid"], "attributes": GOOD} for i in items]})],
              cache_dir=None)
    ok, err = extract_batch(llm, [product("a:1"), product("a:2")])
    assert not err and set(ok) == {"a:1", "a:2"}
    assert ok["a:1"].bluetooth_version == "5.3" and ok["a:1"].ip_rating == "IPX4"


def test_bad_item_is_retried_alone():
    def responder(items):
        if len(items) == 2:  # batch answer has an invalid category for a:2
            return {"items": [{"uid": "a:1", "attributes": GOOD},
                              {"uid": "a:2", "attributes": {**GOOD, "category": "toaster"}}]}
        return {"items": [{"uid": items[0]["uid"], "attributes": GOOD}]}
    fake = FakeProvider(responder)
    ok, err = extract_batch(LLM([fake], cache_dir=None), [product("a:1"), product("a:2")])
    assert not err and set(ok) == {"a:1", "a:2"} and len(fake.prompts) == 2


def test_fallback_to_second_provider_and_cache(tmp_path):
    class Broken(FakeProvider):
        name = "broken"

        def complete_json(self, system, prompt):
            raise KeyError("no candidates")
    good = FakeProvider(lambda items: {"items": [{"uid": items[0]["uid"], "attributes": GOOD}]})
    llm = LLM([Broken(None), good], cache_dir=tmp_path, max_retries=1)
    ok, _ = extract_batch(llm, [product("a:1")])
    assert "a:1" in ok and llm.calls["fallbacks"] == 1
    extract_batch(llm, [product("a:1")])
    assert llm.calls["cache_hits"] == 1 and len(good.prompts) == 1


def test_input_hash_changes_with_content():
    assert input_hash(product("a:1")) != input_hash(product("a:1", title="Airdopes 141 ANC"))


def test_schema_rejects_unknown_category():
    import pytest
    with pytest.raises(Exception):
        Attributes.model_validate({**GOOD, "category": "fridge"})


def test_pick_gemini_model_skips_previews_and_prefers_newest_lite():
    from shopsense.llm import pick_gemini_model
    names = ["models/gemini-2.5-flash", "models/gemini-3.0-flash-lite-preview", "models/gemini-3.0-flash-lite",
             "models/gemini-3.0-pro", "models/gemini-2.5-flash-lite", "models/text-embedding-004"]
    assert pick_gemini_model(names, "gemini-1.5-flash") == "gemini-3.0-flash-lite"
    assert pick_gemini_model(names, "gemini-2.5-flash") == "gemini-2.5-flash"
    assert pick_gemini_model(["models/gemini-3.1-flash"]) == "gemini-3.1-flash"


def test_fatal_error_disables_provider_without_retries():
    from shopsense.llm import Fatal

    class NotFound(FakeProvider):
        def complete_json(self, system, prompt):
            self.prompts.append(prompt)
            raise Fatal("404 model not found")
    nf = NotFound(None)
    llm = LLM([nf], cache_dir=None)
    ok, err = extract_batch(llm, [product("a:1")])
    assert not ok and "404" in err["a:1"] and len(nf.prompts) == 1


def test_gemini_moves_to_next_model_on_404(monkeypatch):
    import shopsense.llm as llm_mod

    class Resp:
        def __init__(self, code, payload=None, text=""):
            self.status_code, self._p, self.text = code, payload, text
        def json(self):
            return self._p
        def raise_for_status(self):
            pass

    listed = {"models": [{"name": f"models/{n}", "supportedGenerationMethods": ["generateContent"]}
                         for n in ("gemini-2.5-flash-lite", "gemini-3.5-flash-lite", "gemini-3.5-flash")]}
    tried = []
    monkeypatch.setattr(llm_mod.requests, "get", lambda *a, **k: Resp(200, listed))

    def post(url, **k):
        tried.append(url.split("/models/")[1].split(":")[0])
        if tried[-1] == "gemini-3.5-flash-lite":
            return Resp(404, text="no longer available to new users")
        return Resp(200, {"candidates": [{"content": {"parts": [{"text": "{}"}]}}]})
    monkeypatch.setattr(llm_mod.requests, "post", post)

    g = llm_mod.Gemini(model="", api_key="k")
    assert g.complete_json("s", "p") == "{}"
    assert tried == ["gemini-3.5-flash-lite", "gemini-2.5-flash-lite"] or tried == ["gemini-3.5-flash-lite", "gemini-3.5-flash"]
    assert g.model == tried[-1]


def test_pick_groq_model():
    from shopsense.llm import GROQ_PREFERENCE, pick_openai_model
    ids = ["whisper-large-v3", "llama-3.1-8b-instant", "llama-3.3-70b-versatile", "openai/gpt-oss-120b"]
    assert pick_openai_model(ids, None, GROQ_PREFERENCE) == "llama-3.3-70b-versatile"
    assert pick_openai_model(ids, "llama-3.1-8b-instant", GROQ_PREFERENCE) == "llama-3.1-8b-instant"
    assert pick_openai_model(["whisper-large-v3", "openai/gpt-oss-120b"], "gone", GROQ_PREFERENCE) == "openai/gpt-oss-120b"


def test_strip_fences():
    from shopsense.llm import _strip_fences
    assert _strip_fences('Sure!\n```json\n{"items": []}\n```') == '{"items": []}'
    assert _strip_fences('Here you go: {"a": 1}') == '{"a": 1}'


def test_busy_provider_rotates_instead_of_sleeping():
    import time
    from shopsense.llm import RateLimited

    class Busy(FakeProvider):
        name = "busy"
        def complete_json(self, system, prompt):
            self.prompts.append(prompt)
            raise RateLimited("503 overloaded")
    busy = Busy(None)
    good = FakeProvider(lambda items: {"items": [{"uid": i["uid"], "attributes": GOOD} for i in items]})
    llm = LLM([busy, good], cache_dir=None, min_intervals={"fake": 0, "busy": 0})
    t0 = time.time()
    for n in range(3):
        ok, _ = extract_batch(llm, [product(f"a:{n}")])
        assert ok
    assert time.time() - t0 < 2              # never slept on the busy one
    assert len(busy.prompts) == 1            # cooling: not retried while cooling down
    assert llm.by_provider == {"fake": 3}


def test_pick_openai_model_never_picks_code_models():
    from shopsense.llm import NVIDIA_PREFERENCE, pick_openai_model
    ids = ["bigcode/starcoder2-15b", "nvidia/nv-embedqa-e5-v5", "mistralai/mixtral-8x7b-instruct-v0.1",
           "google/gemma-2-27b-it", "deepseek-ai/deepseek-coder-6.7b-instruct"]
    assert pick_openai_model(ids, None, NVIDIA_PREFERENCE) == "google/gemma-2-27b-it"
    assert pick_openai_model(ids + ["meta/llama-3.3-70b-instruct"], None, NVIDIA_PREFERENCE) == "meta/llama-3.3-70b-instruct"


def test_groq_token_overflow_is_retryable_not_fatal():
    from shopsense.llm import Retryable, _check

    class R:
        status_code, text = 400, '{"error":{"code":"json_validate_failed","failed_generation":"max completion tokens"}}'
    import pytest
    with pytest.raises(Retryable):
        _check(R())


def test_vertical_prompts_and_schemas():
    from shopsense.extract.extractor import product_prompt_view, system_prompt, _parse_items
    from shopsense.extract.schema import VERTICALS, ALL_CATEGORIES
    assert "kurta" in system_prompt("fashion") and "niacinamide" in system_prompt("beauty")
    assert "tws_earbuds" in ALL_CATEGORIES and "sunscreen" in ALL_CATEGORIES
    p = {"uid": "s:1", "title": "Linen shirt", "product_type": "", "tags": [], "description": "x" * 2000,
         "variants": [{"options": {"Size": "M", "Color": "Blue", "Sleeve": "Full"}}]}
    v = product_prompt_view(p, "fashion")
    assert v["options"] == ["Sleeve: Full"] and len(v["description"]) == 600   # sizes/colours come from rules
    ok, err = _parse_items({"items": [{"uid": "s:1", "attributes": {"category": "shirt", "fabric": "linen",
                                                                   "summary": "Linen shirt."}}]},
                           {"s:1"}, VERTICALS["fashion"][0])
    assert ok["s:1"].fabric == "linen" and not err


def test_variant_facets_rules():
    from shopsense.search.docs import facet_line, variant_facets
    p = {"variants": [{"options": {"Size": "S", "Colour": "Red"}}, {"options": {"Size": "M", "Colour": "Red"}},
                      {"options": {"Title": "Default Title"}}]}
    assert variant_facets(p) == {"sizes": ["S", "M"], "colours": ["Red"]}
    assert facet_line({"fabric": "cotton", "occasion": ["office", "casual"], "fit": None}) == \
        "fabric: cotton; occasion: office, casual"


def test_openai_compatible_walks_past_models_it_cannot_call(monkeypatch):
    from shopsense.llm import Fatal, OpenAICompatible
    p = OpenAICompatible("nvidia", "http://x", "", "k")
    p._resolved, p._candidates, p.model = True, ["a/big-it", "b/small-it"], "a/big-it"
    calls = []

    def fake(system, prompt):
        calls.append(p.model)
        if p.model == "a/big-it":
            raise Fatal('404: {"detail":"Function not found for account"}')
        return "{}"
    monkeypatch.setattr(p, "_complete", fake)
    assert p.complete_json("s", "u") == "{}" and calls == ["a/big-it", "b/small-it"] and p.model == "b/small-it"
