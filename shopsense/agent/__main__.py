"""python -m shopsense.agent "best earbuds for gym under 2500, compare top 3" [--trace]"""
import argparse
import json
import logging

from shopsense.agent.loop import run_agent
from shopsense.agent.tools import Toolbox
from shopsense.llm import LLM, default_providers
from shopsense.search.embed import default_embedder
from shopsense.search.hybrid import Searcher
from shopsense.search.index import HybridIndex

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="+")
    ap.add_argument("--trace", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    emb = default_embedder()
    r = run_agent(" ".join(a.question), Toolbox(Searcher(HybridIndex.load(embedder=emb), emb)), LLM(default_providers()))
    if a.trace:
        for s in r.steps:
            print(f"- {s.thought} -> {s.tool or 'FINAL'} {json.dumps(s.args or {}, ensure_ascii=False)} ({s.ms} ms)")
    print("\n" + r.final + "\n\ncited: " + ", ".join(r.cited_uids))
