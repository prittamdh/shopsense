"""Group listings that are the same product.

Each brand store relists one product many times: channel copies ("- ABHI Marketplace",
"Flipkart Partner Exclusive", "Deal Stock"), limited editions and per-colour pages.
We collapse those into product groups so search shows each product once and the agent
can say "also sold as ... at ₹X".

Pipeline: normalize title -> block by (store, category) -> candidate pairs by model key
or vector similarity -> optional LLM check for the ambiguous band -> union-find groups.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

import numpy as np

from shopsense.llm import LLM

CHANNEL_SUFFIX = re.compile(
    r"\s*[-|–(]\s*(?:[\w ]*partner (?:exclusive|deal store)|abhi marketplace|deal stock|deal|prebook pass|"
    r"telegram exclusive|hdfc cc exclusive|aditya birla[\w ]*|blue tokai|buy 1 get 1 free|"
    r"[\w ]*exclusive)\)?\s*$", re.I)
COLOURS = ("black|white|blue|red|green|grey|gray|silver|gold|pink|purple|beige|olive|teal|navy|"
           "orange|yellow|brown|maroon|cream|ivory|mint|lavender|charcoal|rose|midnight|jet|space")
NOISE_WORDS = re.compile(rf"\b(?:{COLOURS}|deal stock|new|launch|offer)\b", re.I)


def normalize_title(title: str, brand: str | None = None) -> str:
    t = title
    for _ in range(3):  # suffixes can stack: "X - Deal Stock - ABHI Marketplace"
        t = CHANNEL_SUFFIX.sub("", t)
    t = t.split("|")[0]                         # boAt style "Name | marketing copy"
    t = re.sub(r"\(.*?\)", " ", t)
    if brand:
        t = re.sub(rf"\b{re.escape(brand)}\b", " ", t, flags=re.I)
    t = NOISE_WORDS.sub(" ", t)
    t = t.replace("+", " plus ")              # "VS102+" is a different model from "VS102"
    t = re.sub(r"[^\w.]+", " ", t.lower())
    return re.sub(r"\s+", " ", t).strip()


@dataclass
class Listing:
    uid: str
    store: str
    category: str
    title: str
    key: str           # normalized model name
    price: float
    in_stock: bool


class UnionFind:
    def __init__(self, items):
        self.parent = {i: i for i in items}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        self.parent[self.find(a)] = self.find(b)

    def groups(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for i in self.parent:
            out.setdefault(self.find(i), []).append(i)
        return out


VERIFY_SYSTEM = """Decide whether two store listings are the SAME product model (colour, bundle, sales
channel or edition differences still count as same; a different generation, size or model number
does NOT). Return JSON {"same": true|false, "reason": "short"}"""


def candidate_pairs(listings: list[Listing], vectors: np.ndarray | None,
                    sim_high: float = 0.97, sim_low: float = 0.94) -> tuple[list, list]:
    """Return (sure pairs, ambiguous pairs) within each (store, category) block."""
    sure, maybe = [], []
    blocks: dict[tuple, list[int]] = {}
    for i, l in enumerate(listings):
        blocks.setdefault((l.store, l.category), []).append(i)
    for idx in blocks.values():
        by_key: dict[str, list[int]] = {}
        for i in idx:
            by_key.setdefault(listings[i].key, []).append(i)
        for same in by_key.values():
            sure += [(same[0], j) for j in same[1:]]
        if vectors is None or len(idx) < 2:
            continue
        sub = vectors[idx].astype(np.float32)
        sims = sub @ sub.T
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                i, j = idx[a], idx[b]
                if listings[i].key == listings[j].key:
                    continue
                if sims[a, b] >= sim_high and _numbers_agree(listings[i].key, listings[j].key):
                    sure.append((i, j))
                elif sims[a, b] >= sim_low:
                    maybe.append((i, j, float(sims[a, b])))
    return sure, maybe


# words that name a different model in a product line: "Aero Lite" vs "Aero Luxe", "Call Pro" vs "Call Pro Plus"
MODEL_WORDS = {"pro", "plus", "max", "lite", "luxe", "fit", "mini", "ultra", "neo", "prime", "air", "go", "sport",
               "active", "elite", "edge", "nano", "x", "s", "se", "gt", "turbo", "call", "anc", "pods", "buds",
               "classic", "smart", "flex", "hybrid", "gen", "mark", "ii", "iii", "iv", "evo", "z", "r", "v", "a"}


def _numbers_agree(a: str, b: str) -> bool:
    """Model numbers and model words decide identity: 'airdopes 141' vs '161', 'aero lite' vs 'aero luxe'."""
    if set(re.findall(r"\d+", a)) != set(re.findall(r"\d+", b)):
        return False
    return not (set(a.split()) ^ set(b.split())) & MODEL_WORDS


def verify(llm: LLM, a: Listing, b: Listing) -> bool:
    data = llm.complete_json(VERIFY_SYSTEM, json.dumps({"listing_a": a.title, "listing_b": b.title}))
    return bool(isinstance(data, dict) and data.get("same"))


def group_listings(listings: list[Listing], vectors: np.ndarray | None = None,
                   llm: LLM | None = None, max_llm_checks: int = 300) -> tuple[list[list[str]], dict]:
    uf = UnionFind(range(len(listings)))
    sure, maybe = candidate_pairs(listings, vectors)
    for i, j in sure:
        uf.union(i, j)
    checked = merged = 0
    if llm is not None:
        for i, j, _ in sorted(maybe, key=lambda x: -x[2])[:max_llm_checks]:
            if uf.find(i) == uf.find(j) or not _numbers_agree(listings[i].key, listings[j].key):
                continue
            checked += 1
            if verify(llm, listings[i], listings[j]):
                uf.union(i, j)
                merged += 1
    groups = []
    for members in uf.groups().values():
        # canonical listing first: in stock, then cheapest
        members.sort(key=lambda i: (not listings[i].in_stock, listings[i].price))
        groups.append([listings[i].uid for i in members])
    stats = {"listings": len(listings), "groups": len(groups), "sure_pairs": len(sure),
             "ambiguous_pairs": len(maybe), "llm_checked": checked, "llm_merged": merged}
    return groups, stats
