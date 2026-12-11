"""Append today's prices to data/price_history/<date>.csv.gz (feeds the agent's price-history tool)."""
from __future__ import annotations

import csv
import gzip
import json
from datetime import date
from pathlib import Path


def main(data: Path = Path("data")) -> None:
    hist = data / "price_history"
    hist.mkdir(parents=True, exist_ok=True)
    out = hist / f"{date.today().isoformat()}.csv.gz"
    with gzip.open(data / "catalog.jsonl.gz", "rt", encoding="utf-8") as src, \
         gzip.open(out, "wt", newline="", encoding="utf-8") as dst:
        w = csv.writer(dst)
        w.writerow(["uid", "variant_id", "price", "compare_at_price", "available"])
        for line in src:
            p = json.loads(line)
            for v in p["variants"]:
                w.writerow([p["uid"], v["variant_id"], v["price"], v["compare_at_price"], v["available"]])
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
