"""Catalog checks computed from the public products feed plus the LLM-extracted attributes."""
from __future__ import annotations

import collections
import re

from shopsense.search.docs import NON_PRODUCT

# Specs a shopper filters on, per category (fields of extract.schema.Attributes)
KEY_SPECS = {
    "tws_earbuds": ["battery_hours_total", "anc", "bluetooth_version", "ip_rating", "driver_mm"],
    "neckband": ["battery_hours_total", "bluetooth_version", "ip_rating", "driver_mm"],
    "headphones": ["battery_hours_total", "anc", "bluetooth_version", "driver_mm"],
    "speaker": ["output_watts", "battery_hours_total", "ip_rating"],
    "soundbar": ["output_watts"],
    "smartwatch": ["display_inch", "display_type", "battery_days", "bt_calling"],
    "fitness_band": ["display_inch", "battery_days"],
    "power_bank": ["capacity_mah", "output_watts"],
    "charger": ["output_watts"],
}
# Other verticals: the same facets matter across their categories
VERTICAL_SPECS = {"fashion": ["fabric", "fit", "gender"], "beauty": ["skin_type", "concerns", "key_ingredients", "size_ml_g"],
                  "home": ["material", "dimensions", "capacity"]}
SPEC_NAMES = {"fabric": "fabric", "fit": "fit", "gender": "gender", "skin_type": "skin type", "concerns": "concerns",
              "key_ingredients": "key ingredients", "size_ml_g": "size (ml/g)", "material": "material",
              "dimensions": "dimensions", "capacity": "capacity","battery_hours_total": "battery life", "anc": "noise cancellation", "bluetooth_version": "Bluetooth version",
              "ip_rating": "water resistance", "driver_mm": "driver size", "output_watts": "wattage",
              "display_inch": "screen size", "display_type": "display type", "battery_days": "battery days",
              "bt_calling": "Bluetooth calling", "capacity_mah": "capacity (mAh)"}
LONG_TITLE = 90


def _structured_text(p: dict) -> str:
    """What a store's filters and keyword search can see: type, tags, variant options."""
    parts = [p.get("product_type") or "", " ".join(p.get("tags") or [])]
    for v in p.get("variants", []):
        parts += [v.get("title") or "", " ".join(f"{k} {val}" for k, val in (v.get("options") or {}).items())]
    return " ".join(parts).lower()


def specs_for(a: dict) -> list[str]:
    return KEY_SPECS.get(a.get("category")) or VERTICAL_SPECS.get(a.get("_vertical"), [])


def _spec_in_structured(field: str, value, text: str) -> bool:
    if value in (None, "", False, []):
        return False
    if isinstance(value, list):
        return any(str(v).lower() in text for v in value)
    if isinstance(value, str) and field not in ("bluetooth_version", "ip_rating", "display_type"):
        return value.lower() in text
    pats = {"anc": r"\banc\b|noise cancel", "bt_calling": r"calling", "ip_rating": r"ip[x\d]",
            "bluetooth_version": r"bluetooth|bt ?\d", "display_type": re.escape(str(value).lower())}
    if field in pats:
        return re.search(pats[field], text) is not None
    num = f"{value:g}" if isinstance(value, float) else str(value)
    return re.search(rf"\b{re.escape(num)}\b", text) is not None


def catalog_checks(products: list[dict], attrs: dict[str, dict], groups: list[list[str]]) -> dict:
    ps = [p for p in products if not NON_PRODUCT.search(p["title"])]
    n = len(ps)
    pct = lambda k: round(100 * k / n, 1) if n else 0.0  # noqa: E731
    uids = {p["uid"] for p in ps}

    no_type = [p for p in ps if not (p.get("product_type") or "").strip()]
    thin_desc = [p for p in ps if len(p.get("description") or "") < 80]
    no_image = [p for p in ps if not p.get("image")]
    long_title = [p for p in ps if len(p["title"]) > LONG_TITLE]

    # one AI category -> how many different store labels
    labels: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for p in ps:
        a = attrs.get(p["uid"])
        if a:
            labels[a["category"]][(p.get("product_type") or "(blank)").strip() or "(blank)"] += 1
    fragmented = sorted(((c, dict(cnt.most_common())) for c, cnt in labels.items()
                         if c != "other" and len(cnt) >= 3), key=lambda x: -sum(x[1].values()))

    # specs the AI found in free text that the store's structured data (filters) doesn't carry
    spec_total = spec_hidden = 0
    hidden_by_spec: collections.Counter = collections.Counter()
    for p in ps:
        a = attrs.get(p["uid"]) or {}
        st = _structured_text(p)
        for f in specs_for(a):
            if a.get(f) not in (None, "", False, []):
                spec_total += 1
                if not _spec_in_structured(f, a[f], st):
                    spec_hidden += 1
                    hidden_by_spec[SPEC_NAMES[f]] += 1
    missing_spec = collections.Counter()
    for p in ps:
        a = attrs.get(p["uid"]) or {}
        for f in specs_for(a):
            if a.get(f) in (None, []) and f not in ("anc", "bt_calling"):  # absent feature is fine, not a gap
                missing_spec[SPEC_NAMES[f]] += 1

    # same product listed more than once in this store
    dup_groups = [[u for u in g if u in uids] for g in groups]
    dup_groups = [g for g in dup_groups if len(g) > 1]
    by_uid = {p["uid"]: p for p in ps}
    dup_examples = [{"count": len(g), "titles": sorted({by_uid[u]["title"] for u in g}, key=len)[:3]}
                    for g in sorted(dup_groups, key=len, reverse=True)[:5]]
    extra_listings = sum(len(g) - 1 for g in dup_groups)

    oos = sum(not p["in_stock"] for p in ps)
    checks = {
        "products": n,
        "categories": dict(collections.Counter((attrs.get(p["uid"]) or {}).get("category", "unknown")
                                               for p in ps).most_common()),
        "no_category": {"count": len(no_type), "pct": pct(len(no_type)),
                        "examples": list(dict.fromkeys(p["title"][:70] for p in no_type))[:4]},
        "fragmented_categories": fragmented[:5],
        "thin_description": {"count": len(thin_desc), "pct": pct(len(thin_desc))},
        "no_image": {"count": len(no_image), "pct": pct(len(no_image))},
        "long_titles": {"count": len(long_title), "pct": pct(len(long_title)),
                        "examples": [p["title"] for p in sorted(long_title, key=lambda p: -len(p["title"]))[:2]]},
        "hidden_specs": {"found_by_ai": spec_total, "not_filterable": spec_hidden,
                         "pct": round(100 * spec_hidden / spec_total, 1) if spec_total else 0.0,
                         "by_spec": dict(hidden_by_spec.most_common(6))},
        "missing_specs": dict(missing_spec.most_common(6)),
        "duplicates": {"groups": len(dup_groups), "extra_listings": extra_listings,
                       "pct": pct(extra_listings), "examples": dup_examples},
        "out_of_stock": {"count": oos, "pct": pct(oos), "feed_hides_stock": n > 0 and oos / n > 0.95},
    }
    checks["score"] = health_score(checks)
    return checks


def health_score(c: dict) -> int:
    """0-100. Penalties are capped per issue so one problem can't dominate."""
    pen = (min(c["no_category"]["pct"], 100) * 0.25 + min(c["hidden_specs"]["pct"], 100) * 0.25
           + min(c["thin_description"]["pct"], 100) * 0.15 + min(c["duplicates"]["pct"] * 2, 100) * 0.15
           + min(c["long_titles"]["pct"], 100) * 0.10 + min(c["no_image"]["pct"] * 5, 100) * 0.10)
    return max(0, round(100 - pen))
