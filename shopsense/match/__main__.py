"""python -m shopsense.match [--llm]  ->  data/groups.json"""
from __future__ import annotations

import argparse
import gzip
import json
import logging
from pathlib import Path


from shopsense.search.index import load_vectors
from shopsense.llm import LLM, default_providers
from shopsense.match.dedupe import Listing, group_listings, normalize_title
from shopsense.search.docs import build_docs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--llm", action="store_true", help="LLM-verify ambiguous pairs")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    data = Path(args.data)

    docs = build_docs(data)
    vendors = {}
    with gzip.open(data / "catalog.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            p = json.loads(line)
            vendors[p["uid"]] = p.get("vendor")
    listings = [Listing(d["uid"], d["payload"]["store"], d["payload"]["category"], d["payload"]["title"],
                        normalize_title(d["payload"]["title"], vendors.get(d["uid"])),
                        d["payload"]["price"], d["payload"]["in_stock"]) for d in docs]

    vectors = None
    meta_path = data / "index" / "meta.json"
    if meta_path.exists() and not json.loads(meta_path.read_text())["embedder"].startswith("hash"):
        meta = json.loads(meta_path.read_text())
        vecs = load_vectors(data / "index")
        pos = {u: i for i, u in enumerate(meta["uids"])}
        if vecs is not None and all(l.uid in pos for l in listings):
            vectors = vecs[[pos[l.uid] for l in listings]]
    llm = LLM(default_providers()) if args.llm else None
    groups, stats = group_listings(listings, vectors, llm)
    stats["used_vectors"] = vectors is not None
    multi = sorted((g for g in groups if len(g) > 1), key=len, reverse=True)
    (data / "groups.json").write_text(json.dumps({"stats": stats, "groups": multi}, indent=1))
    print(json.dumps(stats, indent=2))
    title = {l.uid: l.title for l in listings}
    for g in multi[:8]:
        print(f"\n{len(g)} listings:", *[f"  - {title[u][:90]}" for u in g], sep="\n")


if __name__ == "__main__":
    main()
