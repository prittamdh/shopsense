# ShopSense

**Live demo:** https://shopsense-bdc5.onrender.com (free tier: the first request after ~15 min idle takes about a minute to wake up)

A shopping assistant built end to end on **real product data scraped from Indian D2C electronics stores**:
polite scraping, LLM attribute extraction, hybrid RAG with citations, duplicate-listing matching,
a tool-calling agent, an evaluation suite, and a FastAPI + web UI you can deploy for free.

It is built the way a Forward Deployed / AI engineer would ship for a customer: messy real data,
free-tier models that get retired or overloaded, and numbers to prove each design choice.

```mermaid
flowchart LR
  A[7 Shopify stores<br/>public products.json] -->|scrape weekly<br/>robots.txt, 2s delay| B[(catalog.jsonl<br/>+ price history)]
  B -->|Gemini → Groq → NVIDIA<br/>batched, validated| C[(attributes:<br/>22 categories, specs)]
  B & C --> D[search docs]
  D -->|bge-small embeddings<br/>local, no quota| E[(Qdrant)]
  D --> F[(BM25)]
  D -->|rules + vectors + LLM check| G[(listing groups)]
  E & F & G --> H[Hybrid search<br/>RRF + typed filters]
  H --> I[Cited answers]
  H --> J[Agent: search, compare,<br/>price_history, alternatives]
  I & J --> K[FastAPI + UI]
  H & I & J --> L[Evals]
```

## What's in it

| Stage | What it does |
|---|---|
| **Scrape** `shopsense/scrape` | Reads only the public Shopify `products.json` feed of boAt, Noise, Boult, Portronics, Fire-Boltt, Mivi, pTron. Checks robots.txt first (Mivi disallows it, so it is skipped), identifies itself, one request at a time with backoff. Raw pages kept; typed `Product` catalog; per-variant price snapshot each run. GitHub Actions runs it every Monday. |
| **Extract** `shopsense/extract` | Store categories are inconsistent ("TWS", "Wireless Earbuds", blank for 90% of pTron), so an LLM maps every product to a closed 22-category taxonomy and a Pydantic spec schema (battery, ANC dB, driver, BT version, IP rating, display, wattage, mAh...). Batches of 10, per-item validation with single-item retry, null-not-guess rules, content-hash incremental runs, on-disk cache. |
| **LLM layer** `shopsense/llm.py` | Provider chain Gemini → Groq → NVIDIA NIM. Models are discovered at runtime (hard-coded ids get retired: `gemini-2.5-flash-lite` 404s for new keys), 4xx disables a provider for the run, 429/503 back off with jitter. |
| **Search** `shopsense/search` | Dense (open-source `bge-small-en-v1.5` embeddings run locally with fastembed, stored in Qdrant; Gemini embeddings optional) + BM25, fused with Reciprocal Rank Fusion. One `SearchFilters` model is applied identically to both (Qdrant payload filter and Python predicate). Price phrases ("under 2k") parsed by rules; LLM query understanding turns free text into typed filters. |
| **Match** `shopsense/match` | Brands relist one product many times (channel copies like "- ABHI Marketplace", "Flipkart Partner Exclusive", colour pages, deal copies). Normalized model keys + embedding similarity inside store/category blocks, model numbers and model words must agree ("VS102" ≠ "VS102+", "Aero Lite" ≠ "Aero Luxe"), thresholds set from the measured similarity of known duplicates vs. different products, LLM verifies the ambiguous band, union-find groups. 4,725 listings → 3,242 products. Search shows each product once. |
| **RAG** `shopsense/rag` | Answers only from numbered sources; every `[n]` is validated against the retrieved set, invalid markers removed, an uncited answer falls back to a plain listing. |
| **Agent** `shopsense/agent` | Provider-agnostic JSON tool loop (works the same on all three providers, easy to log and replay): `search_products`, `get_product`, `compare`, `price_history`, `alternatives`. Step budget, tool errors returned to the model, and only products a tool actually returned can be cited. |
| **Evals** `shopsense/evals.py` | Constraint precision@5 on 25 golden queries (labels come from extracted attributes, no hand labelling); known-item recall@k / MRR on LLM-written shopper queries; per mode: BM25, dense, hybrid, hybrid + LLM filters; LLM-judge faithfulness of cited answers; agent task success, tool calls, latency. Report: [`data/evals/report.md`](data/evals/report.md). |
| **Serve** `shopsense/api` | FastAPI (`/search`, `/answer`, `/agent`, `/product/{uid}`, `/health`) and a dependency-free web UI with product cards and the agent trace. Dockerfile ready for Hugging Face Spaces / Render. |

## Run locally

```bash
pip install -r requirements.txt
pytest -q
export GEMINI_API_KEY=...            # optional GROQ_API_KEY, NVIDIA_API_KEY as fallbacks

python -m shopsense.scrape --stores boat         # scrape (all stores without --stores)
python -m shopsense.extract --limit 40           # LLM extraction, incremental
python -m shopsense.search build                 # embeddings (offline hash embedder if no key)
python -m shopsense.match --llm                  # group duplicate listings
python -m shopsense.search query "anc earbuds under 3000" --mode hybrid
python -m shopsense.rag "best anc earbuds under 3000 for travel"
python -m shopsense.agent --trace "best earbuds for gym under 2500, compare top 3"
python -m shopsense.evals --known-items 100 --judge 15 --agent 10

uvicorn shopsense.api.app:app --reload           # http://localhost:8000
```

In CI: **scrape** (Mondays or manual) → **extract** (after each scrape: extraction, index, matching) → **eval** (manual). Keys live in repo secrets `GEMINI_API_KEY`, `GROQ_API_KEY`, `NVIDIA_API_KEY`.

## Deploy (free)

**Render** (free web service, `render.yaml` blueprint): Dashboard → New → Blueprint → this repo, paste the LLM keys
when asked. Store the service's deploy hook URL as repo secret `RENDER_DEPLOY_HOOK` and the extract workflow
redeploys the site after each weekly data refresh. The free plan sleeps
after 15 idle minutes, so the first request after a pause takes about a minute.

The index loads in memory (~1 s for ~4.7k products), so no external vector DB is needed; set `QDRANT_URL` to use a
Qdrant server instead. A Hugging Face Space workflow (`deploy.yml`, manual) also exists, but Docker Spaces need PRO.

## Results (eval run 2026-12-13, 4,725 products)

| retrieval mode | constraint precision@5 | known-item MRR | recall@5 | p50 latency |
|---|---|---|---|---|
| BM25 | 0.816 | **0.489** | 0.60 | 3 ms |
| dense (bge-small) | 0.896 | 0.284 | 0.41 | 56 ms |
| **hybrid (RRF), default** | **0.928** | 0.375 | 0.51 | 54 ms |
| hybrid, BM25 weighted ×2 | 0.896 | 0.414 | 0.58 | 54 ms |
| hybrid + cross-encoder rerank | 0.912 | 0.484 | **0.63** | 966 ms |

Cited answers: LLM-judge faithfulness 1.0 (15 answers). Agent: 10/10 tasks met the constraints, 1.7 tool calls on average.
No mode wins everything: dense retrieval helps "what fits my needs" queries, while spec-heavy queries for one product
("13mm drivers, 25 hours") favour exact terms; reranking recovers most of that at ~1 s per query. Hybrid stays the
default for the latency, rerank is available as `mode: "rerank"`. Full report: [`data/evals/report.md`](data/evals/report.md).

## Design notes

- **Why scrape brand stores, not marketplaces:** their product feeds are public and robots-permitted; Amazon/Flipkart terms forbid scraping.
- **Why local embeddings:** the Gemini embedding free tier rate-limited a 4.7k-product index build into failure; a 33M-parameter ONNX model embeds the catalog in about a minute on CPU, costs nothing, and serves queries without a key.
- **Why a JSON tool loop instead of native function calling:** one code path across three providers, and the full trace is data the eval suite scores.
- **Why constraint-labelled evals:** thousands of products can't be hand-labelled, but "ANC earbuds under ₹3,000" has an objective answer once attributes are extracted.
- **What doesn't apply here:** each store sells only its own brand, so "same product across stores" is really duplicate listings inside a store; cross-brand comparison is handled by the `alternatives` tool.
