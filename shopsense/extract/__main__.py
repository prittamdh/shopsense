"""python -m shopsense.extract [--limit N] [--batch 8] [--stores boat,noise]

Incremental: a product is re-extracted only when its title/description/options changed.
Writes data/extracted.jsonl.gz and data/extract_report.json.
"""
from __future__ import annotations

import argparse
import gzip
import json
import logging
import time
from collections import Counter
from pathlib import Path

from shopsense.extract.extractor import batched, extract_batch, input_hash
from shopsense.extract.schema import Attributes
from shopsense.llm import LLM, default_providers


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--limit", type=int, help="extract at most N new products (for a trial run)")
    ap.add_argument("--stores")
    ap.add_argument("--min-interval", type=float, default=4.5,
                    help="seconds between API calls (Gemini free tier is ~15 requests/min)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    data = Path(args.data)
    catalog = load_jsonl(data / "catalog.jsonl.gz")
    if args.stores:
        catalog = [p for p in catalog if p["store"] in set(args.stores.split(","))]
    out_path = data / "extracted.jsonl.gz"
    done = {r["uid"]: r for r in load_jsonl(out_path)}

    todo = [p for p in catalog if done.get(p["uid"], {}).get("input_hash") != input_hash(p)]
    if args.limit:
        todo = todo[: args.limit]
    logging.info("%d products in catalog, %d to extract", len(catalog), len(todo))

    llm = LLM(default_providers())
    errors: dict[str, str] = {}
    t0 = time.time()
    for i, batch in enumerate(batched(todo, args.batch), 1):
        started = time.time()
        ok, err = extract_batch(llm, batch)
        errors.update(err)
        for p in batch:
            if p["uid"] in ok:
                done[p["uid"]] = {"uid": p["uid"], "input_hash": input_hash(p),
                                  "attributes": json.loads(ok[p["uid"]].model_dump_json())}
        logging.info("batch %d: %d ok, %d failed (%d/%d done)", i, len(ok), len(err),
                     min(i * args.batch, len(todo)), len(todo))
        if len(llm.dead) == len(llm.providers):
            logging.error("every LLM provider is unusable, stopping: %s", llm.dead)
            break
        if i % 10 == 0:
            _write(out_path, done)
        if llm.calls["api_calls"]:
            time.sleep(max(0.0, args.min_interval - (time.time() - started)))
    _write(out_path, done)

    rows = [Attributes.model_validate(r["attributes"]) for r in done.values()]
    fill = {f: round(100 * sum(1 for a in rows if getattr(a, f) not in (None, [])) / max(len(rows), 1), 1)
            for f in Attributes.model_fields}
    report = {
        "extracted_total": len(done), "this_run": len(todo), "failed_this_run": len(errors), "model": [f"{p.name}:{p.model}" for p in llm.providers],
        "dead_providers": llm.dead,
        "seconds": round(time.time() - t0), "llm_calls": llm.calls,
        "categories": Counter(a.category.value for a in rows).most_common(),
        "fill_rate_pct": fill, "sample_errors": dict(list(errors.items())[:10]),
    }
    (data / "extract_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "fill_rate_pct"}, indent=2))
    if llm.dead and len(llm.dead) == len(llm.providers):
        raise SystemExit(f"no usable LLM provider: {llm.dead}")
    if todo and len(errors) > len(todo) / 2:
        raise SystemExit(f"{len(errors)}/{len(todo)} products failed extraction")


def _write(path: Path, done: dict) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for r in done.values():
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
