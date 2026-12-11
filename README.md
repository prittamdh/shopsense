# ShopSense

A shopping assistant built on **real product data scraped from Indian D2C electronics stores**.
It's a hands-on, end-to-end build of the stack a Forward Deployed / AI engineer ships for customers:
data ingestion, LLM extraction, hybrid RAG, entity matching, a tool-calling agent and evals.

| Stage | What it does | Status |
|---|---|---|
| 1. Scrape | Polite crawler for public Shopify `/products.json` feeds of 7 brands, raw pages kept, typed catalog, weekly price snapshots via GitHub Actions | ✅ |
| 2. Extract | LLM maps every product into one 22-category taxonomy and a validated spec schema (battery, ANC, driver size, wattage...): batched calls, Pydantic validation with per-item retry, Gemini → Groq fallback, content-hash cache so re-runs are incremental | 🛠 |
| 3. Retrieve | Hybrid search: Gemini embeddings in Qdrant + BM25, fused with Reciprocal Rank Fusion; typed filters (price, category, ANC, battery, wattage, stock) applied identically to both; price phrases like "under 2k" parsed from the query. Answers cite products as [n]; markers are checked against the retrieved set and an uncited answer falls back to a plain listing | ✅ |
| 4. Match | Collapse relisted products (sales-channel copies like "- ABHI Marketplace", colour pages, deal copies): normalized model keys + embedding similarity within store/category blocks, model numbers must agree, LLM verifies the ambiguous band; union-find groups. 4,725 listings → 3,715 products on rules alone. Search shows each product once with its other listings | ✅ |
| 5. Agent | Provider-agnostic JSON tool-calling loop (same on Gemini/Groq/NVIDIA) with tools `search_products`, `get_product`, `compare`, `price_history`, `alternatives`; step budget, tool errors fed back to the model, and only products actually returned by a tool can be cited | ✅ |
| 6. Evals | Constraint precision@5 on 25 golden queries (labels come from extracted attributes, no hand labelling), known-item recall@k/MRR on LLM-written shopper queries, per mode (BM25 / dense / hybrid / hybrid + LLM query understanding), LLM-judge faithfulness of cited answers, agent task success and steps; report committed to `data/evals/report.md` by the **eval** workflow | ✅ |
| 7. Ship | FastAPI, small UI, Docker, deploy, demo video | ⏳ |

## Data

Stores (`config/stores.yaml`): boAt, Noise, Boult, Portronics, Fire-Boltt, Mivi, pTron.

Scraping rules the crawler follows:
- reads only the public `products.json` feed, never checkout, account or search pages
- checks `robots.txt` first and skips a store that disallows it
- identifies itself with a User-Agent linking to this repo
- one request at a time, 2 s between pages, backs off on 429/5xx

Output:
- `data/catalog.jsonl.gz`: one normalized `Product` per line (see `shopsense/models.py`)
- `data/price_history/<date>.csv.gz`: per-variant price snapshot each run
- `data/scrape_report.json`: per-store counts and errors

## Run

```bash
pip install -r requirements.txt
pytest -q
python -m shopsense.scrape                 # all stores
python -m shopsense.scrape --stores boat   # one store
```

LLM extraction (needs `GEMINI_API_KEY` and/or `GROQ_API_KEY`):

```bash
python -m shopsense.extract --limit 40   # trial run
python -m shopsense.extract              # everything new or changed
```

Search:

```bash
python -m shopsense.search build                           # embed (uses HashEmbedder offline if no key)
python -m shopsense.search query "anc earbuds under 3000"  # --mode hybrid|dense|bm25
python -m shopsense.rag "best anc earbuds under 3000 for travel"   # cited answer
python -m shopsense.agent --trace "best earbuds for gym under 2500, compare top 3"
```

Or trigger the **scrape** workflow from the Actions tab (it also runs every Monday). The **extract** workflow runs after every successful scrape, or by hand.
