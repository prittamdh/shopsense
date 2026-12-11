"""Grounded answers: retrieve, then let the LLM answer only from numbered product sources.

The model returns JSON with the answer text (using [n] markers) and the source numbers it
relied on. We verify every marker points at a real source and drop the answer to a safe
fallback if it cites nothing, so the UI can always link a claim to a product page.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from shopsense.llm import LLM
from shopsense.search.docs import spec_line
from shopsense.search.filters import SearchFilters
from shopsense.search.hybrid import Hit, Searcher

SYSTEM = """You are a shopping assistant for Indian electronics stores.
Answer ONLY from the numbered product sources given. Every product fact or price you mention
must carry its source marker like [2]. If the sources don't answer the question, say so plainly.
Prices are in INR (₹). Prefer in-stock items. Be concise: at most 6 sentences or a short list.
Return JSON: {"answer": "...", "cited": [source numbers you used]}"""


@dataclass
class Answer:
    text: str
    sources: list[dict]               # the cited products, in marker order
    retrieved: list[Hit] = field(default_factory=list)
    grounded: bool = True


def format_sources(hits: list[Hit]) -> str:
    lines = []
    for n, h in enumerate(hits, 1):
        p = h.payload
        price = f"₹{p['price']:.0f}" + (f" ({p['discount_pct']:.0f}% off)" if p.get("discount_pct") else "")
        lines.append(f"[{n}] {p['title']} | store: {p['store']} | {price} | "
                     f"{'in stock' if p['in_stock'] else 'out of stock'}\n    {p.get('summary') or ''} {spec_line(p)}")
    return "\n".join(lines)


def answer(question: str, searcher: Searcher, llm: LLM, filters: SearchFilters | None = None,
           k: int = 8) -> Answer:
    hits = searcher.search(question, filters=filters, k=k)
    if not hits:
        return Answer("I couldn't find any matching products in the catalog.", [], [], grounded=True)
    prompt = f"Question: {question}\n\nSources:\n{format_sources(hits)}"
    data = llm.complete_json(SYSTEM, prompt)
    text = str(data.get("answer", "")) if isinstance(data, dict) else ""
    markers = [int(m) for m in re.findall(r"\[(\d+)\]", text)]
    valid = [m for m in dict.fromkeys(markers) if 1 <= m <= len(hits)]
    # remove markers that point at nothing rather than show a broken citation
    text = re.sub(r"\[(\d+)\]", lambda m: m.group(0) if 1 <= int(m.group(1)) <= len(hits) else "", text)
    if not valid:
        top = hits[:3]
        fallback = "Here are the closest matches I found:\n" + "\n".join(
            f"- {h.payload['title']} (₹{h.payload['price']:.0f}) [{i}]" for i, h in enumerate(top, 1))
        return Answer(fallback, [h.payload for h in top], hits, grounded=False)
    return Answer(text.strip(), [hits[m - 1].payload for m in valid], hits)


def to_json(a: Answer) -> str:
    return json.dumps({"answer": a.text, "grounded": a.grounded,
                       "sources": [{"title": s["title"], "url": s["url"], "price": s["price"],
                                    "store": s["store"]} for s in a.sources]}, ensure_ascii=False, indent=2)
