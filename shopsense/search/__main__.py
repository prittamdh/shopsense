"""python -m shopsense.search build            # embed docs -> data/index (needs GEMINI_API_KEY)
python -m shopsense.search query "anc earbuds under 3000" [--mode hybrid|dense|bm25]"""
from __future__ import annotations

import argparse
import logging

from shopsense.search.embed import default_embedder
from shopsense.search.hybrid import Searcher
from shopsense.search.index import HybridIndex, build_index


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "query"])
    ap.add_argument("text", nargs="?")
    ap.add_argument("--mode", default="hybrid")
    ap.add_argument("-k", type=int, default=8)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    emb = default_embedder()
    if args.cmd == "build":
        print(build_index(emb))
        return
    s = Searcher(HybridIndex.load(embedder=emb), emb)
    for h in s.search(args.text, k=args.k, mode=args.mode):
        p = h.payload
        print(f"{h.score:.4f} {h.ranks} ₹{p['price']:.0f} [{p['store']}/{p['category']}] {p['title'][:80]}")


if __name__ == "__main__":
    main()
