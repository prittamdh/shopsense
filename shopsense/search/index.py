"""Build and load the hybrid index.

Build (CI, needs the embedding key): docs -> vectors saved to data/index/ (committed, ~7 MB).
Load (API/evals): vectors -> Qdrant (in-process by default, or a server via QDRANT_URL)
plus an in-memory BM25 index over the same docs.
"""
from __future__ import annotations

import gzip
import json
import logging
import os
import re
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client import models as qm
from rank_bm25 import BM25Okapi

from shopsense.search.docs import build_docs
from shopsense.search.embed import Embedder

log = logging.getLogger(__name__)
COLLECTION = "products"


def tokenize(text: str) -> list[str]:
    # split "40mm" -> "40", "mm" so numbers match either way
    return re.findall(r"[a-z]+|\d+(?:\.\d+)?", text.lower())


SHARD_ROWS = 40_000  # ~31 MB per float16 shard before gzip: every file stays far below GitHub's 100 MB limit


def save_vectors(out: Path, vecs: np.ndarray) -> None:
    for old in list(out.glob("vectors*.npy.gz")):
        old.unlink()
    for n, start in enumerate(range(0, max(len(vecs), 1), SHARD_ROWS)):
        with gzip.open(out / f"vectors_{n:03d}.npy.gz", "wb") as f:
            np.save(f, vecs[start:start + SHARD_ROWS])


def load_vectors(out: Path) -> np.ndarray | None:
    shards = sorted(out.glob("vectors_*.npy.gz")) or sorted(out.glob("vectors.npy.gz"))  # old single file
    if not shards:
        return None
    parts = []
    for sh in shards:
        with gzip.open(sh) as f:
            parts.append(np.load(f))
    return np.concatenate(parts) if len(parts) > 1 else parts[0]


def build_index(embedder: Embedder, data: Path = Path("data")) -> Path:
    docs = build_docs(data)
    out = data / "index"
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / "meta.json"
    old = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    cached: dict[str, np.ndarray] = {}
    vecs = load_vectors(out) if old.get("embedder") == embedder.name else None
    if vecs is not None:
        cached = {f"{u}|{h}": vecs[i] for i, (u, h) in enumerate(zip(old["uids"], old["text_hashes"]))}
    hashes = [str(hash_text(d["text"])) for d in docs]
    todo = [i for i, d in enumerate(docs) if f"{d['uid']}|{hashes[i]}" not in cached]
    log.info("%d docs, %d need embedding (%d reused)", len(docs), len(todo), len(docs) - len(todo))
    new = embedder.embed_docs([docs[i]["text"] for i in todo]) if todo else np.zeros((0, embedder.dim))
    new_by_i = dict(zip(todo, new))
    vecs = np.stack([new_by_i[i] if i in new_by_i else cached[f"{d['uid']}|{hashes[i]}"]
                     for i, d in enumerate(docs)]).astype(np.float16)
    save_vectors(out, vecs)
    meta_path.write_text(json.dumps({"embedder": embedder.name, "dim": embedder.dim,
                                     "uids": [d["uid"] for d in docs], "text_hashes": hashes}))
    return out


def hash_text(t: str) -> str:
    import hashlib
    return hashlib.sha1(t.encode()).hexdigest()[:12]


class HybridIndex:
    def __init__(self, docs: list[dict], vectors: np.ndarray, client: QdrantClient | None = None):
        self.docs = docs
        self.by_uid = {d["uid"]: d for d in docs}
        self.stores = {d["payload"]["store"] for d in docs}
        server = bool(os.getenv("QDRANT_URL")) and client is None
        self.client = client or (QdrantClient(url=os.environ["QDRANT_URL"]) if server else QdrantClient(":memory:"))
        self.collection = COLLECTION
        if server:
            # Persistent server: one collection per catalog version, so a restart with unchanged data
            # reuses the stored vectors instead of re-uploading them (startup in seconds at any size).
            fp = hash_text("|".join(d["uid"] + hash_text(d["text"]) for d in docs) + str(vectors.shape))
            self.collection = f"{COLLECTION}_{fp}"
        if server and self.client.collection_exists(self.collection) \
                and self.client.count(self.collection, exact=True).count == len(docs):
            log.info("reusing Qdrant collection %s", self.collection)
        else:
            if self.client.collection_exists(self.collection):
                self.client.delete_collection(self.collection)
            self.client.create_collection(
                self.collection, vectors_config=qm.VectorParams(size=vectors.shape[1], distance=qm.Distance.COSINE))
            if server:
                for field, schema in [("price", "float"), ("category", "keyword"), ("store", "keyword"),
                                      ("in_stock", "bool"), ("anc", "bool"), ("bt_calling", "bool"),
                                      ("battery_hours_total", "float"), ("output_watts", "float")]:
                    self.client.create_payload_index(self.collection, field, field_schema=schema)
            for start in range(0, len(docs), 512):
                chunk = range(start, min(start + 512, len(docs)))
                self.client.upsert(self.collection, points=[
                    qm.PointStruct(id=i, vector=vectors[i].astype(np.float32).tolist(), payload=docs[i]["payload"])
                    for i in chunk])
            if server:  # drop collections of older catalog versions
                for c in self.client.get_collections().collections:
                    if c.name.startswith(COLLECTION + "_") and c.name != self.collection:
                        self.client.delete_collection(c.name)
        self.bm25 = BM25Okapi([tokenize(d["text"]) for d in docs])
        self.group_of: dict[str, int] = {}
        self.groups: list[list[str]] = []

    def set_groups(self, groups: list[list[str]]) -> None:
        """Listings of the same product (see shopsense.match); search shows each product once."""
        self.groups = [[u for u in g if u in self.by_uid] for g in groups]
        self.group_of = {u: gi for gi, g in enumerate(self.groups) for u in g}

    @classmethod
    def load(cls, data: Path = Path("data"), embedder: Embedder | None = None) -> "HybridIndex":
        meta = json.loads((data / "index" / "meta.json").read_text())
        vecs = load_vectors(data / "index")
        docs = {d["uid"]: d for d in build_docs(data)}
        keep = [i for i, u in enumerate(meta["uids"]) if u in docs]
        if embedder is not None and embedder.name != meta["embedder"]:
            raise ValueError(f"index built with {meta['embedder']}, query embedder is {embedder.name}")
        index = cls([docs[meta["uids"][i]] for i in keep], vecs[keep])
        if (data / "groups.json").exists():
            index.set_groups(json.loads((data / "groups.json").read_text())["groups"])
        return index
