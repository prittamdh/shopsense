"""python -m shopsense.rag "best anc earbuds under 3000 for travel" """
import logging
import sys

from shopsense.llm import LLM, default_providers
from shopsense.rag.answer import answer, to_json
from shopsense.search.embed import default_embedder
from shopsense.search.hybrid import Searcher
from shopsense.search.index import HybridIndex

if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    emb = default_embedder()
    print(to_json(answer(" ".join(sys.argv[1:]), Searcher(HybridIndex.load(embedder=emb), emb),
                         LLM(default_providers()))))
