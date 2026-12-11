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
