"""python -m shopsense.scrape [--stores boat,noise] [--out data]"""
from __future__ import annotations

import argparse
import gzip
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import yaml

from shopsense.scrape.normalize import normalize
from shopsense.scrape.shopify import ScrapeBlocked, Store, scrape_store


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/stores.yaml")
    ap.add_argument("--stores", help="comma-separated store ids (default: all)")
    ap.add_argument("--out", default="data")
    ap.add_argument("--delay", type=float, default=2.0)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    stores = [Store(**s) for s in yaml.safe_load(open(args.config))["stores"]]
    if args.stores:
        wanted = set(args.stores.split(","))
        stores = [s for s in stores if s.id in wanted]

    out = Path(args.out)
    now = datetime.now(timezone.utc)
    report = {"scraped_at": now.isoformat(), "stores": {}}
    catalog = out / "catalog.jsonl.gz"
    existing = {}
    if catalog.exists():  # keep stores that were not re-scraped this run
        with gzip.open(catalog, "rt", encoding="utf-8") as f:
            for line in f:
                p = json.loads(line)
                existing[p["uid"]] = p

    for store in stores:
        try:
            raw = scrape_store(store, out, delay_s=args.delay)
        except (ScrapeBlocked, Exception) as e:  # one bad store must not kill the run
            logging.error("%s failed: %s", store.id, e)
            report["stores"][store.id] = {"error": str(e)}
            continue
        existing = {k: v for k, v in existing.items() if not k.startswith(f"{store.id}:")}
        kept = 0
        for r in raw:
            p = normalize(r, store.id, store.base_url, now)
            if p:
                existing[p.uid] = json.loads(p.model_dump_json())
                kept += 1
        report["stores"][store.id] = {"raw": len(raw), "normalized": kept}

    with gzip.open(catalog, "wt", encoding="utf-8") as f:
        for p in existing.values():
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    report["catalog_size"] = len(existing)
    (out / "scrape_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
