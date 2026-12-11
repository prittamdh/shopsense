"""Tools the shopping agent can call. Each returns small JSON-able dicts (token budget matters)."""
from __future__ import annotations

import csv
import gzip
from pathlib import Path

import numpy as np

from shopsense.search.filters import SearchFilters
from shopsense.search.hybrid import Searcher

CARD_FIELDS = ("uid", "title", "store", "category", "price", "discount_pct", "in_stock", "url",
               "summary", "battery_hours_total", "battery_days", "anc", "anc_db", "bt_calling",
               "output_watts", "capacity_mah", "display_inch", "ip_rating", "driver_mm")


def card(p: dict) -> dict:
    return {k: p[k] for k in CARD_FIELDS if p.get(k) not in (None, [], "")}


class Toolbox:
    def __init__(self, searcher: Searcher, data: Path = Path("data")):
        self.s = searcher
        self.data = data
        self._history: dict[str, list[tuple[str, float]]] | None = None

    # ---- tool specs shown to the model -------------------------------------------------
    SPECS = {
        "search_products": {
            "description": "Hybrid search over the catalog. Use filters for hard constraints.",
            "args": {"query": "str", "filters": SearchFilters.model_json_schema()["properties"], "k": "int<=10"},
        },
        "get_product": {"description": "Full details of one product.", "args": {"uid": "str"}},
        "compare": {"description": "Side-by-side specs of 2-5 products.", "args": {"uids": "list[str]"}},
        "price_history": {"description": "Daily price snapshots for a product and whether today is its lowest.",
                          "args": {"uid": "str"}},
        "alternatives": {"description": "Similar products from OTHER brands in a price band.",
                         "args": {"uid": "str", "max_price": "float|null", "k": "int<=5"}},
    }

    def call(self, name: str, args: dict) -> dict:
        fn = getattr(self, name, None)
        if name not in self.SPECS or fn is None:
            return {"error": f"unknown tool {name}"}
        try:
            return fn(**args)
        except Exception as e:  # tool errors go back to the model, not up the stack
            return {"error": f"{type(e).__name__}: {e}"}

    # ---- tools -----------------------------------------------------------------------
    def search_products(self, query: str, filters: dict | None = None, k: int = 6) -> dict:
        f = SearchFilters(**(filters or {}))
        hits = self.s.search(query, filters=f, k=min(int(k), 10))
        return {"results": [card(h.payload) | ({"other_listings": len(h.other_listings)} if h.other_listings else {})
                            for h in hits]}

    def _payload(self, uid: str) -> dict:
        d = self.s.index.by_uid.get(uid)
        if d is None:
            raise KeyError(f"no product {uid}")
        return d["payload"]

    def get_product(self, uid: str) -> dict:
        p = self._payload(uid)
        g = self.s.index.group_of.get(uid)
        others = [self._payload(o) for o in self.s.index.groups[g] if o != uid] if g is not None else []
        return card(p) | {"use_cases": p.get("use_cases"),
                          "other_listings": [{"uid": o["uid"], "price": o["price"], "title": o["title"]}
                                             for o in others[:5]]}

    def compare(self, uids: list[str]) -> dict:
        cards = [card(self._payload(u)) for u in uids[:5]]
        fields = [f for f in CARD_FIELDS if f not in ("uid", "url", "summary") and any(f in c for c in cards)]
        return {"fields": fields, "rows": [{"uid": c["uid"], **{f: c.get(f) for f in fields}} for c in cards]}

    def _load_history(self) -> dict:
        if self._history is None:
            self._history = {}
            for path in sorted((self.data / "price_history").glob("*.csv.gz")):
                day = path.name.split(".")[0]
                with gzip.open(path, "rt") as f:
                    best: dict[str, float] = {}
                    for row in csv.DictReader(f):
                        best[row["uid"]] = min(best.get(row["uid"], 1e12), float(row["price"]))
                for uid, price in best.items():
                    self._history.setdefault(uid, []).append((day, price))
        return self._history

    def price_history(self, uid: str) -> dict:
        h = self._load_history().get(uid, [])
        if not h:
            return {"uid": uid, "snapshots": [], "note": "no history yet"}
        prices = [p for _, p in h]
        return {"uid": uid, "snapshots": [{"date": d, "price": p} for d, p in h[-12:]],
                "lowest": min(prices), "highest": max(prices), "today_is_lowest": prices[-1] <= min(prices),
                "days_tracked": len(h)}

    def alternatives(self, uid: str, max_price: float | None = None, k: int = 3) -> dict:
        p = self._payload(uid)
        hi = max_price or p["price"] * 1.35
        f = SearchFilters(categories=[p["category"]], max_price=hi, min_price=p["price"] * 0.5)
        query = p.get("summary") or p["title"]
        hits = [h for h in self.s.search(query, filters=f, k=20) if h.payload["store"] != p["store"]]
        return {"for": card(p), "alternatives": [card(h.payload) for h in hits[:min(int(k), 5)]]}
