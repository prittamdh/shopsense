"""Join catalog + LLM attributes into search documents with filterable payloads."""
from __future__ import annotations

import gzip
import json
import re
from pathlib import Path

# Listings that are not products you can use: pre-booking passes, gift cards, add-on warranties
NON_PRODUCT = re.compile(r"prebook|pre-book|gift card|e-?gift|extended warranty|protection plan|insurance|"
                         r"\bvoucher\b|\bcoupon\b", re.I)

SPEC_LABELS = {
    "battery_hours_total": "{:g} hours playback", "battery_days": "{:g} days battery",
    "anc_db": "{:g}dB ANC", "driver_mm": "{:g}mm drivers", "bluetooth_version": "Bluetooth {}",
    "latency_ms": "{:g}ms latency", "ip_rating": "{} rated", "display_inch": '{:g}" display',
    "display_type": "{} display", "output_watts": "{:g}W", "capacity_mah": "{}mAh",
    "enc_mics": "{} ENC mics",
}


def _load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def spec_line(a: dict) -> str:
    parts = [fmt.format(a[k]) for k, fmt in SPEC_LABELS.items() if a.get(k) not in (None, "")]
    if a.get("anc") and not a.get("anc_db"):
        parts.append("ANC")
    if a.get("bt_calling"):
        parts.append("Bluetooth calling")
    if a.get("ports"):
        parts.append("ports: " + ", ".join(a["ports"]))
    if a.get("use_cases"):
        parts.append("for " + ", ".join(a["use_cases"]))
    return "; ".join(parts)


def build_docs(data: Path = Path("data"), desc_chars: int = 700) -> list[dict]:
    """One doc per product. Products without LLM attributes are kept (category 'unknown')."""
    attrs = {r["uid"]: r["attributes"] for r in _load(data / "extracted.jsonl.gz")}
    docs = []
    for p in _load(data / "catalog.jsonl.gz"):
        if NON_PRODUCT.search(p["title"]):
            continue
        a = attrs.get(p["uid"], {})
        category = a.get("category", "unknown")
        text = "\n".join(x for x in [
            p["title"],
            f"Category: {category.replace('_', ' ')}" if a else (p.get("product_type") or ""),
            a.get("summary", ""),
            spec_line(a),
            p.get("description", "")[:desc_chars],
        ] if x)
        docs.append({
            "uid": p["uid"], "text": text,
            "payload": {
                "uid": p["uid"], "store": p["store"], "title": p["title"], "url": p["url"],
                "image": p.get("image"), "price": p["min_price"], "max_price": p["max_price"],
                "discount_pct": p.get("max_discount_pct"), "in_stock": p["in_stock"],
                "category": category, "summary": a.get("summary"),
                **{k: a.get(k) for k in ("brand_model", "battery_hours_total", "battery_days", "anc",
                                         "anc_db", "bt_calling", "output_watts", "capacity_mah",
                                         "display_inch", "ip_rating", "driver_mm", "use_cases")},
            },
        })
    return docs
