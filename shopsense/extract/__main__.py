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
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from collections import Counter
from pathlib import Path

from shopsense.extract.extractor import batched, extract_batch, input_hash
from shopsense.extract.schema import Attributes
from shopsense.llm import LLM, default_providers
from shopsense.search.docs import NON_PRODUCT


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
    ap.add_argument("--workers", type=int, default=0, help="parallel batches (default: one per provider)")
    ap.add_argument("--max-minutes", type=float, default=0,
                    help="stop cleanly after this long and save progress (CI has a hard job timeout)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    data = Path(args.data)
    catalog = load_jsonl(data / "catalog.jsonl.gz")
    catalog = [p for p in catalog if not NON_PRODUCT.search(p["title"])]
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
    deadline = t0 + args.max_minutes * 60 if args.max_minutes else None
    workers = args.workers or len(llm.providers)
    batches = list(batched(todo, args.batch))
    stopped = None
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = set()
        it = iter(enumerate(batches, 1))
        finished = 0
        while True:
            while len(pending) < workers and not stopped:
                if deadline and time.time() > deadline:
                    stopped = "time budget reached"
                    break
                if len(llm.dead) == len(llm.providers):
                    stopped = f"no usable provider: {llm.dead}"
                    break
                nxt = next(it, None)
                if nxt is None:
                    break
                pending.add(pool.submit(lambda b: (b, *extract_batch(llm, b)), nxt[1]))
            if not pending:
                break
            done_now, pending = wait(pending, return_when=FIRST_COMPLETED)
            for fut in done_now:
                batch, ok, err = fut.result()
                errors.update(err)
                for p in batch:
                    if p["uid"] in ok:
                        done[p["uid"]] = {"uid": p["uid"], "input_hash": input_hash(p),
                                          "attributes": json.loads(ok[p["uid"]].model_dump_json())}
                finished += 1
                if finished % 10 == 0:
                    _write(out_path, done)
                    logging.info("%d/%d batches, %d failed, providers %s, %.0f s", finished, len(batches),
                                 len(errors), llm.by_provider, time.time() - t0)
    if stopped:
        logging.warning("stopped early: %s", stopped)
    _write(out_path, done)
    remaining = sum(1 for p in catalog if done.get(p["uid"], {}).get("input_hash") != input_hash(p))

    rows = [Attributes.model_validate(r["attributes"]) for r in done.values()]
    fill = {f: round(100 * sum(1 for a in rows if getattr(a, f) not in (None, [])) / max(len(rows), 1), 1)
            for f in Attributes.model_fields}
    report = {
        "extracted_total": len(done), "this_run": len(todo), "failed_this_run": len(errors), "remaining": remaining, "stopped_early": stopped,
        "by_provider": llm.by_provider, "model": [f"{p.name}:{p.model}" for p in llm.providers],
        "dead_providers": llm.dead,
        "seconds": round(time.time() - t0), "llm_calls": llm.calls,
        "categories": Counter(a.category.value for a in rows).most_common(),
        "fill_rate_pct": fill, "sample_errors": dict(list(errors.items())[:10]),
    }
    (data / "extract_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "fill_rate_pct"}, indent=2))
    if llm.dead and len(llm.dead) == len(llm.providers) and not done:
        raise SystemExit(f"no usable LLM provider: {llm.dead}")
    if todo and len(errors) > len(todo) / 2:
        raise SystemExit(f"{len(errors)}/{len(todo)} products failed extraction")


def _write(path: Path, done: dict) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for r in done.values():
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
