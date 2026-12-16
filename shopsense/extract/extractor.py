"""Batch LLM extraction: catalog products -> validated Attributes."""
from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Iterable

from pydantic import ValidationError

from shopsense.extract.schema import VERTICALS, Attributes, Category
from shopsense.llm import LLM

log = logging.getLogger(__name__)

SYSTEM = f"""You extract structured specs for consumer electronics sold in India.
Return JSON: {{"items": [{{"uid": "...", "attributes": {{...}}}}, ...]}} with one item per input product, same uids.
attributes must follow this JSON schema:
{json.dumps(Attributes.model_json_schema(), separators=(",", ":"))}
Rules:
- category must be one of: {", ".join(c.value for c in Category)}.
- Use only facts stated in the title, description, tags or options. If a value is not stated, use null. Never guess.
- Numbers only, no units, in the unit the field name implies (hours, mm, watts, mAh, inches, ms, dB).
- battery_hours_total is the maximum total playback the product claims (with case for earbuds).
- output_watts: speaker/soundbar sound output, or for chargers and power banks the highest charging output.
- use_cases: only uses the text explicitly names or markets for (e.g. "gaming mode" -> gaming). Empty list if none.
- summary: one plain factual sentence (max 30 words) naming the product type and its 2-3 key specs."""

VERTICAL_RULES = {
    "fashion": """- Use only facts stated in the title, description, tags or options. If a value is not stated, use null. Never guess.
- Do not list sizes or colours (they are read from the variant options separately).
- gender: only if the title, tags or description say it (men/women/unisex/kids...).
- occasion: only occasions the text names or clearly markets for.
- summary: one plain factual sentence (max 30 words): garment type, fabric, fit and one standout detail.""",
    "beauty": """- Use only facts stated in the title, description, tags or options. If a value is not stated, use null or []. Never guess.
- key_ingredients: at most 5, the ones the product is marketed on, lower case.
- concerns: the skin or hair problems the product claims to address, lower case.
- size_ml_g: number only, of the main item.
- summary: one plain factual sentence (max 30 words): product type, key ingredient(s), what it is for.""",
    "home": """- Use only facts stated in the title, description, tags or options. If a value is not stated, use null or []. Never guess.
- dimensions and capacity: copy as stated, short.
- summary: one plain factual sentence (max 30 words): product type, material and its key feature.""",
}
DESC_CHARS = 1500
DESC_CHARS_BY_VERTICAL = {"electronics": 1500, "fashion": 600, "beauty": 900, "home": 800}


def system_prompt(vertical: str = "electronics") -> str:
    if vertical == "electronics":
        return SYSTEM
    model, enum = VERTICALS[vertical]
    return (f"""You extract structured attributes for {vertical} products sold online in India.
Return JSON: {{"items": [{{"uid": "...", "attributes": {{...}}}}, ...]}} with one item per input product, same uids.
attributes must follow this JSON schema:
{json.dumps(model.model_json_schema(), separators=(",", ":"))}
Rules:
- category must be one of: {", ".join(c.value for c in enum)}.
""" + VERTICAL_RULES[vertical])


def product_prompt_view(p: dict, vertical: str = "electronics") -> dict:
    opts = sorted({f"{k}: {v}" for var in p["variants"] for k, v in var["options"].items()
                   if vertical == "electronics" or k.lower() not in ("size", "colour", "color")})
    view = {
        "uid": p["uid"],
        "title": p["title"],
        "store_category": p.get("product_type"),
        "tags": p.get("tags", [])[:25],
        "options": opts[:20],
        "description": p.get("description", "")[:DESC_CHARS_BY_VERTICAL.get(vertical, DESC_CHARS)],
    }
    return view


def input_hash(p: dict, vertical: str = "electronics") -> str:
    return hashlib.sha256(json.dumps(product_prompt_view(p, vertical), sort_keys=True).encode()).hexdigest()[:16]


def _parse_items(data, expected: set[str], model=Attributes) -> tuple[dict, dict[str, str]]:
    ok, errors = {}, {}
    items = data.get("items", []) if isinstance(data, dict) else data
    for item in items or []:
        uid = item.get("uid") if isinstance(item, dict) else None
        if uid not in expected:
            continue
        try:
            ok[uid] = model.model_validate(item.get("attributes", {}))
        except ValidationError as e:
            first = e.errors()[0]
            errors[uid] = f"{'.'.join(map(str, first['loc']))}: {first['msg']} (got {str(first.get('input'))[:60]!r})"
    for uid in expected - ok.keys() - errors.keys():
        errors[uid] = "missing from response"
    return ok, errors


def extract_batch(llm: LLM, products: list[dict], vertical: str = "electronics") -> tuple[dict, dict[str, str]]:
    expected = {p["uid"] for p in products}
    prompt = json.dumps([product_prompt_view(p, vertical) for p in products], ensure_ascii=False)
    try:
        data = llm.complete_json(system_prompt(vertical), prompt)
    except RuntimeError as e:
        return {}, {uid: str(e) for uid in expected}
    ok, errors = _parse_items(data, expected, VERTICALS[vertical][0])
    # one retry per failed product, on its own, so one bad item can't sink a batch
    for p in [p for p in products if p["uid"] in errors] if len(products) > 1 else []:
        single_ok, single_err = extract_batch(llm, [p], vertical)
        ok.update(single_ok)
        if p["uid"] in single_ok:
            errors.pop(p["uid"])
        else:
            errors[p["uid"]] = single_err[p["uid"]]
    return ok, errors


def batched(items: list, n: int) -> Iterable[list]:
    for i in range(0, len(items), n):
        yield items[i:i + n]
