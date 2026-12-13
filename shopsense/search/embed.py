"""Embedding backends.

GeminiEmbedder: real semantic embeddings (model discovered at runtime, like the LLM).
HashEmbedder: deterministic, offline feature hashing; used in tests and as a no-key fallback
so the whole pipeline runs without any API key (quality is BM25-like, not semantic).
"""
from __future__ import annotations

import hashlib
import logging
import os
import re
import time
from functools import lru_cache
from typing import Protocol

import numpy as np
import requests

log = logging.getLogger(__name__)
API = "https://generativelanguage.googleapis.com/v1beta"


class Embedder(Protocol):
    name: str
    dim: int
    def embed_docs(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


def _normalize(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.where(n == 0, 1, n)


class HashEmbedder:
    def __init__(self, dim: int = 512):
        self.dim, self.name = dim, f"hash-{dim}"

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        words = re.findall(r"\w+", text.lower())
        feats = words + [w[i:i + 3] for w in words for i in range(max(1, len(w) - 2))]
        for f in feats:
            h = int.from_bytes(hashlib.md5(f.encode()).digest()[:4], "little")
            v[h % self.dim] += 1 if h & 1 << 31 else -1
        return v

    def embed_docs(self, texts):
        return _normalize(np.stack([self._vec(t) for t in texts]))

    def embed_query(self, text):
        return _normalize(self._vec(text))


class GeminiEmbedder:
    def __init__(self, api_key: str | None = None, model: str | None = None, dim: int = 768):
        self.api_key = api_key or os.environ["GEMINI_API_KEY"]
        self.dim = dim
        self.model = model or os.getenv("GEMINI_EMBED_MODEL") or self._discover()
        self.name = f"gemini:{self.model}:{dim}"

    def _discover(self) -> str:
        r = requests.get(f"{API}/models", params={"pageSize": 1000},
                         headers={"x-goog-api-key": self.api_key}, timeout=30)
        r.raise_for_status()
        names = [m["name"].removeprefix("models/") for m in r.json().get("models", [])
                 if "embedContent" in m.get("supportedGenerationMethods", [])]
        stable = [n for n in names if n.startswith("gemini-embedding") and "exp" not in n and "preview" not in n]
        pool = stable or [n for n in names if "embedding" in n]
        if not pool:
            raise RuntimeError(f"no embedding model available: {names}")
        chosen = sorted(pool, key=lambda n: [int(x) for x in re.findall(r"\d+", n)], reverse=True)[0]
        log.info("Gemini embedding model: %s", chosen)
        return chosen

    def _call(self, texts: list[str], task: str) -> np.ndarray:
        body = {"requests": [{"model": f"models/{self.model}", "content": {"parts": [{"text": t}]},
                              "taskType": task, "outputDimensionality": self.dim} for t in texts]}
        for attempt in range(6):
            r = requests.post(f"{API}/models/{self.model}:batchEmbedContents", json=body,
                              headers={"x-goog-api-key": self.api_key}, timeout=120)
            if r.status_code in (429, 500, 503):
                wait = min(120, 5 * 2**attempt)
                log.warning("embed %s, sleeping %ss", r.status_code, wait)
                time.sleep(wait)
                continue
            r.raise_for_status()
            return _normalize(np.array([e["values"] for e in r.json()["embeddings"]], dtype=np.float32))
        raise RuntimeError("embedding failed after retries")

    def embed_docs(self, texts, batch: int = 20):
        out = []
        for i in range(0, len(texts), batch):
            out.append(self._call(texts[i:i + batch], "RETRIEVAL_DOCUMENT"))
            log.info("embedded %d/%d", min(i + batch, len(texts)), len(texts))
            time.sleep(4)  # free tier is tokens-per-minute limited
        return np.vstack(out)

    @lru_cache(maxsize=2048)
    def embed_query(self, text):
        return self._call([text], "RETRIEVAL_QUERY")[0]


class LocalEmbedder:
    """Open-source embeddings on CPU via fastembed (ONNX). No API key, no quota, ~1-2 min for
    5k products on a laptop or CI runner; the same model embeds queries at serving time."""

    def __init__(self, model: str | None = None):
        from fastembed import TextEmbedding  # optional dependency
        self.model_name = model or os.getenv("LOCAL_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
        self.model = TextEmbedding(self.model_name, cache_dir=os.getenv("FASTEMBED_CACHE", ".cache/fastembed"))
        self.dim = len(next(iter(self.model.embed(["probe"]))))
        self.name = f"local:{self.model_name}:{self.dim}"

    def embed_docs(self, texts):
        return _normalize(np.array(list(self.model.embed(texts, batch_size=64)), dtype=np.float32))

    @lru_cache(maxsize=2048)
    def embed_query(self, text):
        return _normalize(np.array(next(iter(self.model.query_embed(text))), dtype=np.float32))


def default_embedder() -> Embedder:
    """SHOPSENSE_EMBEDDER = local (default) | gemini | hash."""
    kind = os.getenv("SHOPSENSE_EMBEDDER", "local")
    if kind == "gemini":
        return GeminiEmbedder()
    if kind == "local":
        try:
            return LocalEmbedder()
        except Exception as e:  # fastembed missing or model download blocked
            log.warning("local embedder unavailable (%s); using hash embedder", e)
    return HashEmbedder()
