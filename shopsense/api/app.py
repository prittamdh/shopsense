"""FastAPI service: search, cited answers and the agent over one in-memory index.

uvicorn shopsense.api.app:app --reload
"""
from __future__ import annotations

import time
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from shopsense.agent.loop import run_agent
from shopsense.agent.tools import Toolbox, card
from shopsense.llm import LLM, default_providers
from shopsense.rag.answer import answer
from shopsense.search.embed import default_embedder
from shopsense.search.filters import SearchFilters
from shopsense.search.hybrid import Searcher
from shopsense.search.index import HybridIndex
from shopsense.search.understand import understand

STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    t0 = time.time()
    emb = default_embedder()
    index = HybridIndex.load(embedder=emb)
    STATE["searcher"] = Searcher(index, emb)
    STATE["tools"] = Toolbox(STATE["searcher"])
    providers = default_providers()
    STATE["llm"] = LLM(providers) if providers else None
    STATE["info"] = {"products": len(index.docs), "groups": len(index.groups), "embedder": emb.name,
                     "llm": [f"{p.name}:{p.model or 'auto'}" for p in providers],
                     "load_seconds": round(time.time() - t0, 1)}
    yield


app = FastAPI(title="ShopSense", version="0.1", lifespan=lifespan)


def _llm() -> LLM:
    if STATE.get("llm") is None:
        raise HTTPException(503, "No LLM key configured on the server")
    return STATE["llm"]


class SearchReq(BaseModel):
    query: str
    filters: SearchFilters | None = None
    k: int = Field(8, le=30)
    mode: str = "hybrid"
    understand: bool = False


class AskReq(BaseModel):
    question: str
    history: list[dict] = Field(default_factory=list, description="[{role, content}] earlier turns")


@app.get("/health")
def health():
    return {"ok": True, **STATE.get("info", {})}


@app.post("/search")
def search(req: SearchReq):
    t0 = time.time()
    if req.mode == "rerank" and STATE["searcher"].reranker is None:
        try:  # loaded on first use: costs ~1 s per query, see data/evals/report.md
            from shopsense.search.hybrid import CrossEncoderReranker
            STATE["searcher"].reranker = CrossEncoderReranker()
        except Exception as e:
            raise HTTPException(400, f"rerank unavailable: {e}")
    if req.mode not in ("hybrid", "dense", "bm25", "rerank"):
        raise HTTPException(400, "mode must be hybrid, dense, bm25 or rerank")
    q, f = (understand(req.query, _llm()) if req.understand else (req.query, req.filters))
    hits = STATE["searcher"].search(q, filters=f, k=req.k, mode=req.mode)
    return {"query": q, "filters": f.model_dump(exclude_none=True) if f else None,
            "ms": round((time.time() - t0) * 1000),
            "results": [card(h.payload) | {"image": h.payload.get("image"), "why": h.ranks,
                                           "other_listings": len(h.other_listings)} for h in hits]}


@app.post("/answer")
def rag_answer(req: AskReq):
    t0 = time.time()
    a = answer(req.question, STATE["searcher"], _llm())
    return {"answer": a.text, "grounded": a.grounded, "ms": round((time.time() - t0) * 1000),
            "sources": [card(s) | {"image": s.get("image")} for s in a.sources]}


@app.post("/agent")
def agent(req: AskReq):
    t0 = time.time()
    r = run_agent(req.question, STATE["tools"], _llm(), history=req.history[-6:])
    by_uid = STATE["searcher"].index.by_uid
    return {"answer": r.final, "stopped": r.stopped_reason, "ms": round((time.time() - t0) * 1000),
            "products": [card(by_uid[u]["payload"]) | {"image": by_uid[u]["payload"].get("image")}
                         for u in r.cited_uids],
            "trace": [{k: v for k, v in asdict(s).items() if k != "result"} | {"result_size": len(str(s.result or ""))}
                      for s in r.steps]}


@app.get("/product/{uid}")
def product(uid: str):
    try:
        return STATE["tools"].get_product(uid) | STATE["tools"].price_history(uid)
    except KeyError:
        raise HTTPException(404, "unknown product")


AUDIT = Path("data/audit")


@app.get("/audit")
def audit_index():
    if not (AUDIT / "index.html").exists():
        raise HTTPException(404, "no audits yet: python -m shopsense.audit")
    return FileResponse(AUDIT / "index.html")


@app.get("/audit/{store}")
def audit_report(store: str):
    page = AUDIT / f"{store}.html"
    if not store.isalnum() or not page.exists():
        raise HTTPException(404, "unknown store")
    return FileResponse(page)


@app.get("/")
def ui():
    return FileResponse(Path(__file__).parent / "static" / "index.html")
