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
import yaml

from shopsense.extract.schema import VERTICALS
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
    ap.add_argument("--dry-run", action="store_true", help="print how many products need extraction and exit")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    data = Path(args.data)
    catalog = load_jsonl(data / "catalog.jsonl.gz")
    catalog = [p for p in catalog if not NON_PRODUCT.search(p["title"])]
    if args.stores:
        catalog = [p for p in catalog if p["store"] in set(args.stores.split(","))]
    out_path = data / "extracted.jsonl.gz"
    done = {r["uid"]: r for r in load_jsonl(out_path)}
    vert = store_verticals()
    V = lambda p: vert.get(p["store"], "electronics")  # noqa: E731

    todo = [p for p in catalog if done.get(p["uid"], {}).get("input_hash") != input_hash(p, V(p))]
    if args.dry_run:
        print(len(todo))
        return
    if args.limit:
        todo = todo[: args.limit]
    logging.info("%d products in catalog, %d to extract", len(catalog), len(todo))

    llm = LLM(default_providers())
    errors: dict[str, str] = {}
    t0 = time.time()
    deadline = t0 + args.max_minutes * 60 if args.max_minutes else None
    workers = args.workers or len(llm.providers)
    # batches never mix verticals (one prompt/schema per call); short fashion listings go 15 at a time
    batches = [(v, b) for v in VERTICALS for b in batched([p for p in todo if V(p) == v],
                                                          args.batch + (5 if v == "fashion" else 0))]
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
                pending.add(pool.submit(lambda vb: (vb[1], *extract_batch(llm, vb[1], vb[0])), nxt[1]))
            if not pending:
                break
            done_now, pending = wait(pending, return_when=FIRST_COMPLETED)
            for fut in done_now:
                batch, ok, err = fut.result()
                errors.update(err)
                for p in batch:
                    if p["uid"] in ok:
                        done[p["uid"]] = {"uid": p["uid"], "input_hash": input_hash(p, V(p)),
                                          "attributes": json.loads(ok[p["uid"]].model_dump_json())}
                        if V(p) != "electronics":
                            done[p["uid"]]["vertical"] = V(p)
                finished += 1
                if finished % 10 == 0:
                    _write(out_path, done)
                    logging.info("%d/%d batches, %d failed, providers %s, %.0f s", finished, len(batches),
                                 len(errors), llm.by_provider, time.time() - t0)
    if stopped:
        logging.warning("stopped early: %s", stopped)
    _write(out_path, done)
    remaining = sum(1 for p in catalog if done.get(p["uid"], {}).get("input_hash") != input_hash(p, V(p)))

    fill, cats = {}, Counter()
    for v, (model, _) in VERTICALS.items():
        rows = [r["attributes"] for r in done.values() if r.get("vertical", "electronics") == v]
        cats.update(f"{v}/{a['category']}" for a in rows)
        if rows:
            fill[v] = {f: round(100 * sum(1 for a in rows if a.get(f) not in (None, [])) / len(rows), 1)
                       for f in model.model_fields}
    report = {
        "extracted_total": len(done), "this_run": len(todo), "failed_this_run": len(errors), "remaining": remaining, "stopped_early": stopped,
        "by_provider": llm.by_provider, "model": [f"{p.name}:{p.model}" for p in llm.providers],
        "dead_providers": llm.dead,
        "seconds": round(time.time() - t0), "llm_calls": llm.calls,
        "by_vertical": dict(Counter(r.get("vertical", "electronics") for r in done.values())),
        "categories": cats.most_common(),
        "fill_rate_pct": fill, "sample_errors": dict(list(errors.items())[:10]),
    }
    (data / "extract_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "fill_rate_pct"}, indent=2))
    if llm.dead and len(llm.dead) == len(llm.providers) and not done:
        raise SystemExit(f"no usable LLM provider: {llm.dead}")
    if todo and len(errors) > len(todo) / 2:
        raise SystemExit(f"{len(errors)}/{len(todo)} products failed extraction")


def store_verticals(config: str = "config/stores.yaml") -> dict[str, str]:
    return {s["id"]: s.get("vertical", "electronics") for s in yaml.safe_load(open(config))["stores"]}


def _write(path: Path, done: dict) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for r in done.values():
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
