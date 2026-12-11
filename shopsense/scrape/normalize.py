"""Turn raw Shopify product JSON into the typed Product schema."""
from __future__ import annotations

import html
import re
from datetime import datetime, timezone
from html.parser import HTMLParser

from shopsense.models import Product, Variant


class _TextExtractor(HTMLParser):
    BLOCK = {"p", "br", "li", "div", "tr", "h1", "h2", "h3", "h4", "h5", "h6"}

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self._skip += 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style") and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)


def html_to_text(raw: str | None) -> str:
    if not raw:
        return ""
    p = _TextExtractor()
    p.feed(raw)
    text = html.unescape("".join(p.parts))
    text = re.sub(r"[ \t ]+", " ", text)
    text = re.sub(r"\s*\n\s*", "\n", text)
    return text.strip()


def _price(v) -> float | None:
    try:
        f = float(v)
        return f if f > 0 else None
    except (TypeError, ValueError):
        return None


def _dt(v: str | None) -> datetime | None:
    return datetime.fromisoformat(v) if v else None


def normalize(raw: dict, store_id: str, base_url: str, scraped_at: datetime | None = None) -> Product | None:
    option_names = [o.get("name", f"option{i+1}") for i, o in enumerate(raw.get("options", []))]
    variants = []
    for v in raw.get("variants", []):
        price = _price(v.get("price"))
        if price is None:
            continue
        opts = {name: v.get(f"option{i+1}") for i, name in enumerate(option_names)
                if v.get(f"option{i+1}") and v.get(f"option{i+1}") != "Default Title"}
        variants.append(Variant(
            variant_id=str(v["id"]), title=v.get("title") or "", sku=v.get("sku") or None,
            price=price, compare_at_price=_price(v.get("compare_at_price")),
            available=bool(v.get("available", True)), options=opts,
        ))
    if not variants:
        return None

    prices = [v.price for v in variants]
    discounts = [100 * (1 - v.price / v.compare_at_price) for v in variants
                 if v.compare_at_price and v.compare_at_price > v.price]
    tags = raw.get("tags") or []
    if isinstance(tags, str):
        tags = [t.strip() for t in tags.split(",") if t.strip()]
    images = raw.get("images") or []

    return Product(
        uid=f"{store_id}:{raw['id']}", store=store_id, product_id=str(raw["id"]),
        handle=raw["handle"], url=f"{base_url}/products/{raw['handle']}",
        title=raw.get("title", "").strip(), vendor=raw.get("vendor") or None,
        product_type=raw.get("product_type") or None, tags=tags,
        description=html_to_text(raw.get("body_html")),
        image=images[0]["src"] if images else None,
        variants=variants, min_price=min(prices), max_price=max(prices),
        max_discount_pct=round(max(discounts), 1) if discounts else None,
        in_stock=any(v.available for v in variants),
        published_at=_dt(raw.get("published_at")), updated_at=_dt(raw.get("updated_at")),
        scraped_at=scraped_at or datetime.now(timezone.utc),
    )
