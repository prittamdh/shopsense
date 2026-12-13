# ShopSense eval report

_2026-12-13 19:51 UTC, catalog 4725 products, embedder `local:BAAI/bge-small-en-v1.5:384`_

## Retrieval: constraint precision@5 (golden queries)
| mode | precision@5 | p50 latency |
|---|---|---|
| bm25 | 0.816 | 3 ms |
| dense | 0.896 | 67 ms |
| hybrid | 0.928 | 51 ms |
| hybrid+llm_filters | 0.912 | 4928 ms |

## Retrieval: known-item search (100 LLM-written queries)
| mode | MRR | recall@1 | recall@5 | recall@10 |
|---|---|---|---|---|
| bm25 | 0.489 | 0.38 | 0.6 | 0.76 |
| dense | 0.284 | 0.2 | 0.41 | 0.46 |
| hybrid | 0.375 | 0.26 | 0.51 | 0.65 |

## Cited answers (LLM judge)
```json
{
 "faithfulness": 1.0,
 "grounded_rate": 1.0,
 "p50_ms": 4589,
 "n": 15,
 "unsupported_examples": []
}
```

## Agent tasks
```json
{
 "task_success": 1.0,
 "no_citation_rate": 0.0,
 "avg_tool_calls": 1.7,
 "p50_seconds": 12.6,
 "n": 10
}
```

LLM calls: `{'cache_hits': 0, 'api_calls': 186, 'fallbacks': 16, 'busy': 4}`
