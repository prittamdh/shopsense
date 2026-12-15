"""Structured filters, applied identically to Qdrant (dense) and in Python (BM25)."""
from __future__ import annotations

import re

from pydantic import BaseModel, Field
from qdrant_client import models as qm


class SearchFilters(BaseModel):
    max_price: float | None = Field(None, description="Upper price bound in INR")
    min_price: float | None = None
    categories: list[str] = Field(default_factory=list, description="Taxonomy values, e.g. tws_earbuds")
    stores: list[str] = Field(default_factory=list)
    in_stock_only: bool = True
    anc: bool | None = None
    bt_calling: bool | None = None
    min_battery_hours: float | None = None
    min_output_watts: float | None = None

    def to_qdrant(self) -> qm.Filter | None:
        must: list = []
        if self.max_price is not None or self.min_price is not None:
            must.append(qm.FieldCondition(key="price", range=qm.Range(gte=self.min_price, lte=self.max_price)))
        if self.categories:
            must.append(qm.FieldCondition(key="category", match=qm.MatchAny(any=self.categories)))
        if self.stores:
            must.append(qm.FieldCondition(key="store", match=qm.MatchAny(any=self.stores)))
        if self.in_stock_only:
            must.append(qm.FieldCondition(key="in_stock", match=qm.MatchValue(value=True)))
        for key in ("anc", "bt_calling"):
            if getattr(self, key) is not None:
                must.append(qm.FieldCondition(key=key, match=qm.MatchValue(value=getattr(self, key))))
        if self.min_battery_hours is not None:
            must.append(qm.FieldCondition(key="battery_hours_total", range=qm.Range(gte=self.min_battery_hours)))
        if self.min_output_watts is not None:
            must.append(qm.FieldCondition(key="output_watts", range=qm.Range(gte=self.min_output_watts)))
        return qm.Filter(must=must) if must else None

    def matches(self, p: dict) -> bool:
        def ge(v, bound):
            return bound is None or (v is not None and v >= bound)
        return (
            (self.max_price is None or p["price"] <= self.max_price)
            and ge(p["price"], self.min_price)
            and (not self.categories or p["category"] in self.categories)
            and (not self.stores or p["store"] in self.stores)
            and (not self.in_stock_only or p["in_stock"])
            and (self.anc is None or p.get("anc") == self.anc)
            and (self.bt_calling is None or p.get("bt_calling") == self.bt_calling)
            and ge(p.get("battery_hours_total"), self.min_battery_hours)
            and ge(p.get("output_watts"), self.min_output_watts)
        )


_NUM = r"(?:rs\.?|inr|₹)?\s*([\d,]+(?:\.\d+)?)\s*(k)?"


def _amount(num: str, k: str | None) -> float:
    return float(num.replace(",", "")) * (1000 if k else 1)


def parse_price(query: str) -> tuple[str, SearchFilters]:
    """Cheap rule-based pass for price phrases; the agent does full LLM query understanding."""
    q, f = query, SearchFilters()
    m = re.search(rf"between\s+{_NUM}\s+(?:and|to|-)\s+{_NUM}", q, re.I)
    if m:
        f.min_price, f.max_price = _amount(m[1], m[2]), _amount(m[3], m[4])
        return (q[:m.start()] + q[m.end():]).strip(), f
    m = re.search(rf"(?:under|below|less than|upto|up to|within|<)\s*{_NUM}", q, re.I)
    if m:
        f.max_price = _amount(m[1], m[2])
        q = q[:m.start()] + q[m.end():]
    m = m or re.search(rf"{_NUM}\s*(?:tak|tk|ke andar|ke under|se kam|ke niche|max)\b", q, re.I)  # Hinglish
    if m and f.max_price is None:
        f.max_price = _amount(m[1], m[2])
        q = q[:m.start()] + q[m.end():]
    m = re.search(rf"(?:above|over|more than|>)\s*{_NUM}", q, re.I)
    if m:
        f.min_price = _amount(m[1], m[2])
        q = q[:m.start()] + q[m.end():]
    return re.sub(r"\s+", " ", q).strip(), f
