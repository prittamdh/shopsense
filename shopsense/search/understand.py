"""LLM query understanding: free text -> rewritten query + typed SearchFilters.

"noise cancelling buds under 2k for the gym" ->
  query "noise cancelling earbuds gym", filters {categories: [tws_earbuds], anc: true, max_price: 2000}
Cached like every LLM call, so repeated queries cost nothing.
"""
from __future__ import annotations

import json

from pydantic import ValidationError

from shopsense.extract.schema import Category
from shopsense.llm import LLM
from shopsense.search.filters import SearchFilters, parse_price

SYSTEM = f"""Turn a shopping query into search parameters. Return JSON:
{{"query": "keywords to search, without the budget", "filters": {{...}}}}
filters fields (omit any the user did not ask for): {json.dumps(SearchFilters.model_json_schema()["properties"])}
categories must come from: {", ".join(c.value for c in Category)}.
Only set a boolean filter (anc, bt_calling) when the user explicitly asks for that feature.
Convert budgets like "2k", "₹1,500", "under 3000" to numbers."""


def understand(query: str, llm: LLM) -> tuple[str, SearchFilters]:
    fallback_q, fallback_f = parse_price(query)
    try:
        data = llm.complete_json(SYSTEM, query)
        f = SearchFilters(**{k: v for k, v in (data.get("filters") or {}).items() if v is not None})
        f.categories = [c for c in f.categories if c in Category.__members__]
        return (data.get("query") or fallback_q).strip(), f
    except (RuntimeError, ValidationError, AttributeError, TypeError):
        return fallback_q, fallback_f
