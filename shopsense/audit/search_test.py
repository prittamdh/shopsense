"""Shopper queries against (a) a keyword search like a default store search and (b) ShopSense.

The keyword baseline is deliberately generous: it drops filler words (English and Hinglish) and
applies the price limit for it, so the gap it shows is only about understanding the query.
A result counts as relevant when its AI-extracted attributes satisfy the query's `expect`
(same rule as evals/golden.yaml).
"""
from __future__ import annotations

import re
from pathlib import Path

import yaml

from shopsense.evals import satisfies
from shopsense.search.filters import parse_price

STOP = set("""a an the for with and or of to in on my me i is it that this which who what best good
new buy want need something some any jo ke ki ka liye wala wali wale mein me se tak andar na ho hai
chahiye under below above""".split())


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def keyword_search(products: list[dict], payload: dict[str, dict], query: str, k: int = 5) -> list[dict]:
    q, f = parse_price(query)
    terms = [t for t in _words(q) if t not in STOP]
    if not terms:
        return []
    out = []
    for p in products:
        fields = " ".join([p["title"], p.get("product_type") or "", " ".join(p.get("tags") or []),
                           p.get("vendor") or "", " ".join(v.get("title") or "" for v in p["variants"])])
        words = set(_words(fields))
        if all(any(w.startswith(t) for w in words) for t in terms):
            pl = payload.get(p["uid"])
            if pl and (f.max_price is None or pl["price"] <= f.max_price) and \
                    (f.min_price is None or pl["price"] >= f.min_price):
                title_hits = sum(t in _words(p["title"]) for t in terms)
                out.append((title_hits, pl))
    out.sort(key=lambda x: -x[0])
    return [pl for _, pl in out[:k]]


def queries_for(categories: dict[str, int], min_products: int = 3) -> list[dict]:
    qs = (yaml.safe_load(Path("evals/golden.yaml").read_text())["queries"]
          + yaml.safe_load(Path("evals/audit_queries.yaml").read_text())["queries"])
    return [g for g in qs if any(categories.get(c, 0) >= min_products for c in g["expect"]["category"])]


def search_test(store: str, products: list[dict], searcher, categories: dict[str, int], k: int = 5) -> dict:
    payload = {u: d["payload"] for u, d in searcher.index.by_uid.items() if d["payload"]["store"] == store}
    mine = [p for p in products if p["uid"] in payload]
    rows = []
    for g in queries_for(categories):
        kw = keyword_search(mine, payload, g["q"], k)
        q, f = parse_price(g["q"])
        f.stores, f.in_stock_only = [store], False
        ss = [h.payload for h in searcher.search(q, filters=f, k=k)]
        rows.append({"q": g["q"],
                     "keyword": {"results": len(kw), "relevant": sum(satisfies(p, g["expect"]) for p in kw),
                                 "top": [p["title"] for p in kw[:2]]},
                     "shopsense": {"results": len(ss), "relevant": sum(satisfies(p, g["expect"]) for p in ss),
                                   "top": [p["title"] for p in ss[:2]]}})
    n = len(rows) or 1
    summary = {side: {"zero_results_pct": round(100 * sum(r[side]["results"] == 0 for r in rows) / n),
                      "useful_pct": round(100 * sum(r[side]["relevant"] > 0 for r in rows) / n),
                      "precision@5": round(sum(r[side]["relevant"] for r in rows) / (k * n), 3)}
               for side in ("keyword", "shopsense")}
    return {"queries": len(rows), "summary": summary, "rows": rows}
