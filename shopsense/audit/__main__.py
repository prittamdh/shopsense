from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
import logging
from pathlib import Path

import yaml

from shopsense.audit.checks import catalog_checks
from shopsense.audit.report import render, render_index

DATA, OUT = Path("data"), Path("data/audit")


def _load(p: Path) -> list[dict]:
    with gzip.open(p, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def main() -> None:
    ap = argparse.ArgumentParser(description="Catalog health report per store")
    ap.add_argument("--stores", nargs="*", help="store ids (default: all scraped)")
    ap.add_argument("--no-search", action="store_true", help="skip the search test (no index/embedder needed)")
    ap.add_argument("--demo-url", default="https://shopsense-bdc5.onrender.com")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    stores = {s["id"]: s for s in yaml.safe_load(open("config/stores.yaml"))["stores"]}
    catalog = _load(DATA / "catalog.jsonl.gz")
    attrs = {r["uid"]: {**r["attributes"], "_vertical": r.get("vertical", "electronics")}
             for r in _load(DATA / "extracted.jsonl.gz")}
    groups = json.loads((DATA / "groups.json").read_text())["groups"] if (DATA / "groups.json").exists() else []
    present = sorted({p["store"] for p in catalog})
    ids = args.stores or present

    searcher = None
    if not args.no_search:
        from shopsense.search.embed import default_embedder
        from shopsense.search.hybrid import Searcher
        from shopsense.search.index import HybridIndex
        emb = default_embedder()
        searcher = Searcher(HybridIndex.load(embedder=emb), emb)

    OUT.mkdir(parents=True, exist_ok=True)
    date = dt.date.today().isoformat()
    for sid in ids:
        prods = [p for p in catalog if p["store"] == sid]
        if not prods:
            continue
        meta = stores.get(sid, {"name": sid, "base_url": ""})
        checks = catalog_checks(prods, attrs, groups)
        audit = {"id": sid, "name": meta["name"], "base_url": meta["base_url"], "date": date, "checks": checks}
        if searcher is not None and sid in searcher.index.stores:
            from shopsense.audit.search_test import search_test
            audit["search"] = search_test(sid, prods, searcher, checks["categories"])
        (OUT / f"{sid}.json").write_text(json.dumps(audit, indent=1, ensure_ascii=False))
        (OUT / f"{sid}.html").write_text(render(audit, args.demo_url))
        s = audit.get("search", {}).get("summary", {})
        logging.info("%-11s score %3d | no type %5.1f%% | hidden specs %5.1f%% | dup extra %4d | useful kw %s%% -> ai %s%%",
                     sid, checks["score"], checks["no_category"]["pct"], checks["hidden_specs"]["pct"],
                     checks["duplicates"]["extra_listings"], s.get("keyword", {}).get("useful_pct"),
                     s.get("shopsense", {}).get("useful_pct"))
    audits = [json.loads(p.read_text()) for p in sorted(OUT.glob("*.json"))]
    (OUT / "index.html").write_text(render_index(audits))


if __name__ == "__main__":
    main()
