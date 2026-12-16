"""Polite scraper for the public Shopify /products.json feed.

- Checks robots.txt before touching the feed and stops if it is disallowed.
- One request at a time per store with a fixed delay, retries with backoff on 429/5xx.
- Saves the raw pages untouched (data/raw) so normalization can be re-run offline.
"""
from __future__ import annotations

import gzip
import json
import logging
import time
import urllib.robotparser
from dataclasses import dataclass
from pathlib import Path

import requests

log = logging.getLogger(__name__)

USER_AGENT = "shopsense-research-bot/0.1 (+https://github.com/prittamdh/shopsense)"
PAGE_LIMIT = 250          # Shopify's max page size
MAX_PAGES = 60            # hard stop: 15k products per store


@dataclass
class Store:
    id: str
    name: str
    base_url: str
    vertical: str = "electronics"


class ScrapeBlocked(Exception):
    pass


def robots_allows(session: requests.Session, store: Store, path: str = "/products.json") -> bool:
    rp = urllib.robotparser.RobotFileParser()
    resp = session.get(f"{store.base_url}/robots.txt", timeout=20)
    if resp.status_code >= 400:
        return True  # no robots.txt means no restrictions
    rp.parse(resp.text.splitlines())
    return rp.can_fetch(USER_AGENT, f"{store.base_url}{path}")


def _get_with_retry(session: requests.Session, url: str, params: dict, tries: int = 4) -> requests.Response:
    for attempt in range(tries):
        resp = session.get(url, params=params, timeout=30)
        if resp.status_code == 429 or resp.status_code >= 500:
            wait = int(resp.headers.get("Retry-After", 0)) or 5 * 2**attempt
            log.warning("%s -> %s, sleeping %ss", url, resp.status_code, wait)
            time.sleep(wait)
            continue
        return resp
    resp.raise_for_status()
    return resp


def scrape_store(store: Store, out_dir: Path, delay_s: float = 2.0) -> list[dict]:
    """Fetch every product of one store; writes raw JSON pages and returns the product dicts."""
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})

    if not robots_allows(session, store):
        raise ScrapeBlocked(f"robots.txt disallows /products.json on {store.base_url}")

    raw_dir = out_dir / "raw" / store.id
    raw_dir.mkdir(parents=True, exist_ok=True)
    products: list[dict] = []
    for page in range(1, MAX_PAGES + 1):
        resp = _get_with_retry(session, f"{store.base_url}/products.json",
                               {"limit": PAGE_LIMIT, "page": page})
        if resp.status_code != 200 or "json" not in resp.headers.get("Content-Type", ""):
            raise ScrapeBlocked(f"{store.id}: page {page} returned {resp.status_code} "
                                f"({resp.headers.get('Content-Type')}) - not a Shopify feed?")
        batch = resp.json().get("products", [])
        if not batch:
            break
        with gzip.open(raw_dir / f"page_{page:03d}.json.gz", "wt", encoding="utf-8") as f:
            json.dump(batch, f)
        products.extend(batch)
        log.info("%s page %d: %d products (total %d)", store.id, page, len(batch), len(products))
        if len(batch) < PAGE_LIMIT:
            break
        time.sleep(delay_s)
    return products
