"""Evaluation suite. python -m shopsense.evals [--known-items 100] [--judge 15] [--agent]

1. Constraint precision@5 on golden queries (evals/golden.yaml), per retrieval mode.
2. Known-item retrieval: LLM writes a shopper-style query for a sampled product; we measure
   whether search finds that product (or any listing of the same product): recall@1/5/10, MRR.
3. RAG faithfulness: an LLM judge checks every claim in cited answers against the sources.
4. Agent tasks: constraint satisfaction of cited products, steps, latency.
Results -> data/evals/report.json and data/evals/report.md
"""
from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import time
from pathlib import Path

import yaml

from shopsense.llm import LLM, default_providers
from shopsense.search.embed import default_embedder
from shopsense.search.filters import SearchFilters, parse_price
from shopsense.search.hybrid import Searcher
from shopsense.search.index import HybridIndex

MODES = ("bm25", "dense", "hybrid", "hybrid_bm25x2", "rerank")
# label -> (search mode, RRF weights)
CONFIGS = {"bm25": ("bm25", None), "dense": ("dense", None), "hybrid": ("hybrid", {"bm25": 1, "dense": 1}),
           "hybrid_bm25x2": ("hybrid", {"bm25": 2, "dense": 1}), "rerank": ("rerank", {"bm25": 1, "dense": 1})}


def run_config(s: Searcher, label: str, query: str, filters=None, k: int = 10):
    mode, weights = CONFIGS[label]
    s.weights = weights or {"bm25": 1, "dense": 1}
    return s.search(query, filters=filters, k=k, mode=mode)


def available(s: Searcher) -> list[str]:
    return [m for m in MODES if m != "rerank" or s.reranker is not None]
OUT = Path("data/evals")


def satisfies(p: dict, e: dict) -> bool:
    def ge(field, key):
        return key not in e or (p.get(field) is not None and p[field] >= e[key])
    text = (p.get("title", "") + " " + (p.get("summary") or "")).lower()
    return ((not e.get("category") or p.get("category") in e["category"])
            and ("anc" not in e or p.get("anc") == e["anc"])
            and ("bt_calling" not in e or p.get("bt_calling") == e["bt_calling"])
            and ("max_price" not in e or p["price"] <= e["max_price"])
            and ge("battery_hours_total", "min_battery_hours") and ge("battery_days", "min_battery_days")
            and ge("output_watts", "min_output_watts") and ge("capacity_mah", "min_capacity_mah")
            and ("text" not in e or re.search(e["text"], text) is not None))


def eval_constraints(s: Searcher, k: int = 5, llm: LLM | None = None) -> dict:
    from shopsense.search.understand import understand
    golden = yaml.safe_load(open("evals/golden.yaml"))["queries"]
    out = {}
    for mode in available(s) + (["hybrid+llm_filters"] if llm else []):
        precs, lat = [], []
        for g in golden:
            t0 = time.time()
            if mode == "hybrid+llm_filters":
                q, f = understand(g["q"], llm)
                hits = s.search(q, filters=f, k=k)
            else:
                hits = run_config(s, mode, g["q"], k=k)
            lat.append((time.time() - t0) * 1000)
            precs.append(sum(satisfies(h.payload, g["expect"]) for h in hits) / k)
        out[mode] = {"precision@5": round(statistics.mean(precs), 3),
                     "p50_ms": round(statistics.median(lat)), "queries": len(golden)}
    return out


KI_SYSTEM = """Write ONE short search query (4-10 words) a shopper in India might type when looking for
this exact product, WITHOUT using its model name or brand. Mention 1-2 distinguishing specs and
optionally a budget. Return JSON {"query": "..."}"""


def known_items(s: Searcher, llm: LLM, n: int, seed: int = 7) -> list[dict]:
    path = OUT / "known_items.jsonl"
    items = [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []
    if len(items) >= n:
        return items[:n]
    pool = [d for d in s.index.docs if d["payload"]["category"] not in ("unknown", "other")
            and d["payload"].get("summary") and d["payload"]["in_stock"]]
    seen_groups = set()
    random.Random(seed).shuffle(pool)
    for d in pool:
        if len(items) >= n:
            break
        g = s.index.group_of.get(d["uid"], d["uid"])
        if g in seen_groups:
            continue
        seen_groups.add(g)
        p = d["payload"]
        q = llm.complete_json(KI_SYSTEM, json.dumps({"title": p["title"], "summary": p["summary"],
                                                      "price": p["price"]}))
        if isinstance(q, dict) and q.get("query"):
            items.append({"uid": d["uid"], "query": q["query"]})
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(i, ensure_ascii=False) for i in items))
    return items


def eval_known_items(s: Searcher, items: list[dict]) -> dict:
    out = {}
    for mode in available(s):
        rr, at = [], {1: 0, 5: 0, 10: 0}
        for it in items:
            target = s.index.groups[s.index.group_of[it["uid"]]] if it["uid"] in s.index.group_of else [it["uid"]]
            # in_stock_only off so the target is always findable; price parsing still applies
            q, f = parse_price(it["query"])
            f.in_stock_only = False
            hits = run_config(s, mode, q, filters=f, k=10)
            rank = next((i for i, h in enumerate(hits, 1) if h.uid in target), None)
            rr.append(1 / rank if rank else 0)
            for kk in at:
                at[kk] += bool(rank and rank <= kk)
        out[mode] = {"MRR": round(statistics.mean(rr), 3),
                     **{f"recall@{kk}": round(v / len(items), 3) for kk, v in at.items()}, "n": len(items)}
    return out


JUDGE_SYSTEM = """You grade a shopping assistant's answer for faithfulness. Given the sources and the
answer, list each factual claim about a product (price, spec, feature, availability) and whether the
cited source supports it. Return JSON {"claims": N, "supported": M, "unsupported": ["..."]}"""


def eval_rag(s: Searcher, llm: LLM, n: int) -> dict:
    from shopsense.rag.answer import answer, format_sources
    golden = yaml.safe_load(open("evals/golden.yaml"))["queries"][:n]
    scores, grounded, lat = [], 0, []
    bad = []
    for g in golden:
        t0 = time.time()
        a = answer(g["q"], s, llm)
        lat.append((time.time() - t0) * 1000)
        grounded += a.grounded
        if not a.retrieved:
            continue
        v = llm.complete_json(JUDGE_SYSTEM, f"Sources:\n{format_sources(a.retrieved)}\n\nAnswer:\n{a.text}")
        if isinstance(v, dict) and v.get("claims"):
            scores.append(v.get("supported", 0) / v["claims"])
            bad += [f"{g['q']}: {u}" for u in v.get("unsupported", [])[:2]]
    return {"faithfulness": round(statistics.mean(scores), 3) if scores else None,
            "grounded_rate": round(grounded / len(golden), 3), "p50_ms": round(statistics.median(lat)),
            "n": len(golden), "unsupported_examples": bad[:8]}


def eval_agent(s: Searcher, llm: LLM, n: int) -> dict:
    from shopsense.agent.loop import run_agent
    from shopsense.agent.tools import Toolbox
    golden = yaml.safe_load(open("evals/golden.yaml"))["queries"][:n]
    tb = Toolbox(s)
    ok, steps, lat, empty = 0, [], [], 0
    for g in golden:
        t0 = time.time()
        r = run_agent(g["q"] + ". Recommend the best 2-3 options.", tb, llm)
        lat.append(time.time() - t0)
        steps.append(len(r.tools_used))
        cited = [s.index.by_uid[u]["payload"] for u in r.cited_uids if u in s.index.by_uid]
        if not cited:
            empty += 1
        elif all(satisfies(p, g["expect"]) for p in cited):
            ok += 1
    return {"task_success": round(ok / len(golden), 3), "no_citation_rate": round(empty / len(golden), 3),
            "avg_tool_calls": round(statistics.mean(steps), 2), "p50_seconds": round(statistics.median(lat), 1),
            "n": len(golden)}


def to_markdown(r: dict) -> str:
    lines = ["# ShopSense eval report", "", f"_{r['run_at']}, catalog {r['catalog']} products, "
             f"embedder `{r['embedder']}`_", "", "## Retrieval: constraint precision@5 (golden queries)",
             "| mode | precision@5 | p50 latency |", "|---|---|---|"]
    lines += [f"| {m} | {v['precision@5']} | {v['p50_ms']} ms |" for m, v in r["constraints"].items()]
    if "known_items" in r:
        lines += ["", f"## Retrieval: known-item search ({r['known_items']['hybrid']['n']} LLM-written queries)",
                  "| mode | MRR | recall@1 | recall@5 | recall@10 |", "|---|---|---|---|---|"]
        lines += [f"| {m} | {v['MRR']} | {v['recall@1']} | {v['recall@5']} | {v['recall@10']} |"
                  for m, v in r["known_items"].items()]
    for key, title in (("rag", "Cited answers (LLM judge)"), ("agent", "Agent tasks")):
        if key in r:
            lines += ["", f"## {title}", "```json", json.dumps(r[key], indent=1, ensure_ascii=False), "```"]
    if "llm_calls" in r:
        lines += ["", f"LLM calls: `{r['llm_calls']}`"]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--known-items", type=int, default=0)
    ap.add_argument("--judge", type=int, default=0, help="RAG faithfulness on first N golden queries")
    ap.add_argument("--agent", type=int, default=0, help="agent tasks on first N golden queries")
    args = ap.parse_args()
    emb = default_embedder()
    index = HybridIndex.load(embedder=emb)
    s = Searcher(index, emb)
    try:
        from shopsense.search.hybrid import CrossEncoderReranker
        s.reranker = CrossEncoderReranker()
    except Exception as e:  # optional: model download may be unavailable
        print(f"reranker unavailable: {e}")
    report = {"run_at": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "catalog": len(index.docs),
              "embedder": emb.name}
    llm = LLM(default_providers()) if (args.known_items or args.judge or args.agent) else None
    report["constraints"] = eval_constraints(s, llm=llm)
    if args.known_items:
        report["known_items"] = eval_known_items(s, known_items(s, llm, args.known_items))
    if args.judge:
        report["rag"] = eval_rag(s, llm, args.judge)
    if args.agent:
        report["agent"] = eval_agent(s, llm, args.agent)
    if llm:
        report["llm_calls"] = llm.calls
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    (OUT / "report.md").write_text(to_markdown(report))
    print(to_markdown(report))


if __name__ == "__main__":
    main()
