"""Minimal JSON-mode LLM client with provider fallback and an on-disk cache.

Providers are tried in order; a provider is used only if its API key is set.
Every successful response is cached by sha256(model + prompt), so re-runs are free
and deterministic.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import random
import threading
import re

import requests

log = logging.getLogger(__name__)


class Provider(Protocol):
    name: str
    model: str
    def complete_json(self, system: str, prompt: str) -> str: ...


class RateLimited(Exception):
    pass


class Fatal(Exception):
    """A request that will never succeed as sent (bad model name, bad key): don't retry it."""


class Retryable(Exception):
    """A bad answer for this request only (e.g. the model ran out of tokens mid-JSON)."""


def _check(r: requests.Response) -> None:
    if r.status_code in (429, 503):  # quota or "model overloaded": wait and retry
        raise RateLimited(r.text[:200])
    if r.status_code == 400 and re.search(r"json_validate_failed|failed_generation|max.*tokens", r.text):
        raise Retryable(r.text[:200])
    if 400 <= r.status_code < 500:
        raise Fatal(f"{r.status_code}: {r.text[:300]}")
    r.raise_for_status()


_SKIP = re.compile(r"preview|exp|tts|image|live|audio|embedding|thinking|learnlm|gemma", re.I)


def rank_gemini_models(model_names: list[str], wanted: str | None = None) -> list[str]:
    """Stable Gemini text models the key can list, best first.

    Model ids get retired (and listed models can still 404 for new keys), so instead of
    hard-coding one we rank what the API offers: the requested model if listed, then
    stable flash-lite models newest first, then flash models newest first.
    """
    names = [n.removeprefix("models/") for n in model_names]

    def version(n: str) -> tuple:
        m = re.search(r"gemini-(\d+(?:\.\d+)?)", n)
        return (float(m.group(1)) if m else 0.0, -len(n))

    ranked: list[str] = [wanted] if wanted and wanted in names else []
    for family in ("flash-lite", "flash"):
        cands = [n for n in names if re.fullmatch(rf"gemini-[\d.]+-{family}(-\d+)?", n) and not _SKIP.search(n)]
        ranked += [n for n in sorted(cands, key=version, reverse=True) if n not in ranked]
    if not ranked:
        raise Fatal(f"no usable Gemini flash model among {names[:20]}")
    return ranked


def pick_gemini_model(model_names: list[str], wanted: str | None = None) -> str:
    return rank_gemini_models(model_names, wanted)[0]


@dataclass
class Gemini:
    model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", ""))  # blank = newest available
    api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    name: str = "gemini"
    _resolved: bool = False
    _candidates: list[str] = field(default_factory=list)

    def resolve_model(self) -> None:
        if self._resolved:
            return
        r = requests.get("https://generativelanguage.googleapis.com/v1beta/models",
                         params={"pageSize": 1000}, headers={"x-goog-api-key": self.api_key}, timeout=30)
        _check(r)
        usable = [m["name"] for m in r.json().get("models", [])
                  if "generateContent" in m.get("supportedGenerationMethods", [])]
        self._candidates = rank_gemini_models(usable, self.model or None)
        chosen = self._candidates.pop(0)
        if self.model and chosen != self.model:
            log.warning("Gemini model %s not available, using %s", self.model, chosen)
        log.info("Gemini model: %s", chosen)
        self.model, self._resolved = chosen, True

    def complete_json(self, system: str, prompt: str) -> str:
        self.resolve_model()
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0},
        }
        r = requests.post(url, json=body, headers={"x-goog-api-key": self.api_key}, timeout=120)
        if r.status_code == 404 and self._candidates:
            # listed but retired for this key: move to the next-best model and retry
            log.warning("Gemini model %s unavailable (%s), trying %s",
                        self.model, r.text[:120].replace("\n", " "), self._candidates[0])
            self.model = self._candidates.pop(0)
            return self.complete_json(system, prompt)
        if r.status_code == 429 and "PerDay" in r.text and self._candidates:
            # free-tier daily quotas are per model: when one is used up, the next model has its own
            log.warning("Gemini %s daily quota used up, switching to %s", self.model, self._candidates[0])
            self.model = self._candidates.pop(0)
            return self.complete_json(system, prompt)
        _check(r)
        return r.json()["candidates"][0]["content"]["parts"][0]["text"]


# NVIDIA retired the free endpoints of older models (llama-3.x, gemma-3): they stay listed but 404.
# Prefer current free-endpoint text models (build.nvidia.com, Dec 2026); fast ones first.
NVIDIA_PREFERENCE = [r"nemotron-3\.5-lightning", r"glm-5.*flash", r"minimax-m3.*flash", r"nemotron-3\.5-bolt",
                     r"nemotron-3-ultra", r"kimi-k3", r"llama-3\.3-70b-instruct", r"qwen.*instruct"]
# Free-plan limits (admin.mistral.ai → Rate limits, Dec 2026): mistral-large-2512 gets 250k tokens/min,
# medium/small only 20k (two of our batches a minute), so the dated large model goes first.
MISTRAL_PREFERENCE = [r"^mistral-large-\d{4}$", r"^mistral-large-latest$", r"^mistral-medium-latest$", r"^mistral-small-latest$"]
GROQ_PREFERENCE = [r"llama-?4.*maverick", r"llama-3\.3-70b", r"gpt-oss-120b", r"qwen.*32b", r"llama.*70b"]


def rank_openai_models(ids: list[str], wanted: str | None, preference: list[str]) -> list[str]:
    """Usable chat models, best first: the requested one, then preference patterns in order, then the
    biggest instruction-tuned models (up to ~405B). Hosts list models a key can't actually call
    (NVIDIA answers 404 'Function not found'), so callers walk down this list."""
    usable = [i for i in ids if not re.search(r"whisper|tts|guard|embed|rerank|vision|-vl|audio|playai|ocr|moderation|"
                                              r"code|coder|starcoder|reward|parse|translat|safety", i, re.I)]
    out = [wanted] if wanted and wanted in ids else []
    for pat in preference:
        out += sorted((i for i in usable if re.search(pat, i, re.I) and i not in out), reverse=True)

    def size(i: str) -> float:
        m = re.search(r"(\d+(?:\.\d+)?)b\b", i, re.I)
        return float(m.group(1)) if m and float(m.group(1)) <= 405 else 0.0
    chat = [i for i in usable if re.search(r"instruct|chat|-it\b|gpt-oss|latest", i, re.I) and i not in out]
    return out + sorted(chat, key=size, reverse=True)


def pick_openai_model(ids: list[str], wanted: str | None, preference: list[str]) -> str:
    ranked = rank_openai_models(ids, wanted, preference)
    if not ranked:
        raise Fatal(f"no usable chat model among {ids[:30]}")
    return ranked[0]


@dataclass
class OpenAICompatible:
    """Groq, Mistral, OpenRouter... anything speaking /chat/completions."""
    name: str
    base_url: str
    model: str
    api_key: str
    preference: list[str] = field(default_factory=list)
    json_mode: bool = True   # some hosts reject response_format; then we parse the text
    _resolved: bool = False
    _candidates: list[str] = field(default_factory=list)

    def resolve_model(self) -> None:
        if self._resolved:
            return
        r = requests.get(f"{self.base_url}/models", headers={"Authorization": f"Bearer {self.api_key}"}, timeout=30)
        _check(r)
        ids = [m["id"] for m in r.json().get("data", []) if m.get("active", True)]
        self._candidates = rank_openai_models(ids, self.model or None, self.preference)[:8]
        if self.model and self.model not in self._candidates:
            # a configured model may be callable without being listed; if it isn't, the 404 walks on
            self._candidates.insert(0, self.model)
        if not self._candidates:
            raise Fatal(f"no usable chat model among {ids[:30]}")
        self.model, self._resolved = self._candidates[0], True
        log.info("%s model: %s (of %d listed)", self.name, self.model, len(ids))

    def complete_json(self, system: str, prompt: str) -> str:
        self.resolve_model()
        while True:
            try:
                return self._complete(system, prompt)
            except Fatal as e:
                # listed but not callable with this key: try the next candidate model
                if not re.match(r"40[34]|400: .*(model|not found|does not exist)", str(e), re.I) \
                        or self.model not in self._candidates or len(self._candidates) < 2:
                    raise
                self._candidates.remove(self.model)
                log.warning("%s: %s unavailable (%s); trying %s", self.name, self.model, str(e)[:80], self._candidates[0])
                self.model = self._candidates[0]

    def _complete(self, system: str, prompt: str) -> str:
        r = requests.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": self.model, "temperature": 0, "max_tokens": 8192,
                  **({"reasoning_effort": "low"} if "gpt-oss" in self.model else {}),
                  **({"response_format": {"type": "json_object"}} if self.json_mode else {}),
                  "messages": [{"role": "system", "content": system},
                               {"role": "user", "content": prompt}]},
            timeout=120,
        )
        _check(r)
        text = r.json()["choices"][0]["message"]["content"]
        return text if self.json_mode else _strip_fences(text)


def _strip_fences(text: str) -> str:
    """Pull the JSON object out of a reply that may wrap it in prose or ```json fences."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)  # reasoning models
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    text = m.group(1) if m else text
    start = min((i for i in (text.find("{"), text.find("[")) if i >= 0), default=0)
    return text[start:].strip()


def default_providers() -> list[Provider]:
    providers: list[Provider] = []
    if os.getenv("GEMINI_API_KEY"):
        providers.append(Gemini())
    if os.getenv("GROQ_API_KEY"):
        providers.append(OpenAICompatible("groq", "https://api.groq.com/openai/v1",
                                          os.getenv("GROQ_MODEL", ""), os.environ["GROQ_API_KEY"],
                                          preference=GROQ_PREFERENCE))
    if os.getenv("NVIDIA_API_KEY"):
        providers.append(OpenAICompatible("nvidia", "https://integrate.api.nvidia.com/v1",
                                          os.getenv("NVIDIA_MODEL", ""), os.environ["NVIDIA_API_KEY"],
                                          preference=NVIDIA_PREFERENCE, json_mode=False))
    if os.getenv("MISTRAL_API_KEY"):
        providers.append(OpenAICompatible("mistral", "https://api.mistral.ai/v1",
                                          os.getenv("MISTRAL_MODEL", "mistral-large-2512"), os.environ["MISTRAL_API_KEY"],
                                          preference=MISTRAL_PREFERENCE))
    return providers


class LLM:
    """Provider router.

    Providers are tried in preference order, but a busy one (429/503) is put on a cooldown
    and the call moves straight to the next provider instead of sleeping, so with several
    keys throughput adds up. Each provider is also paced to its free-tier rate
    (min_interval seconds between requests) and is safe to call from several threads.
    """

    def __init__(self, providers: list[Provider], cache_dir: Path | None = Path(".cache/llm"),
                 max_retries: int = 6, min_intervals: dict[str, float] | None = None):
        if not providers:
            raise RuntimeError("No LLM provider configured: set GEMINI_API_KEY, GROQ_API_KEY, NVIDIA_API_KEY or MISTRAL_API_KEY")
        self.providers = providers
        self.cache_dir = cache_dir
        self.max_retries = max_retries  # per call, counted across providers
        self.calls = {"cache_hits": 0, "api_calls": 0, "fallbacks": 0, "busy": 0}
        self.by_provider: dict[str, int] = {}
        self.dead: dict[str, str] = {}  # provider -> fatal error; skipped for the rest of the run
        self.min_interval = {"gemini": 4.2, "groq": 2.1, "nvidia": 1.6, "mistral": 1.1, **(min_intervals or {})}
        self._cool_until: dict[str, float] = {}
        self._strikes: dict[str, int] = {}
        self._next_slot: dict[str, float] = {}
        self._lock = threading.Lock()
        if cache_dir:
            cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_path(self, p: Provider, system: str, prompt: str) -> Path | None:
        if not self.cache_dir:
            return None
        key = hashlib.sha256(f"{p.name}:{p.model}\n{system}\n{prompt}".encode()).hexdigest()
        return self.cache_dir / f"{key}.json"

    def _live(self) -> list[Provider]:
        return [p for p in self.providers if p.name not in self.dead]

    def _pace(self, p: Provider) -> None:
        """Reserve the provider's next request slot and sleep until it."""
        with self._lock:
            now = time.time()
            slot = max(now, self._next_slot.get(p.name, 0.0))
            self._next_slot[p.name] = slot + self.min_interval.get(p.name, 0.0)
        if slot > now:
            time.sleep(slot - now)

    def _cool(self, p: Provider) -> float:
        with self._lock:
            n = self._strikes[p.name] = self._strikes.get(p.name, 0) + 1
            wait = min(120.0, 5 * 2 ** (n - 1)) + random.uniform(0, 2)
            self._cool_until[p.name] = time.time() + wait
            self.calls["busy"] += 1
        return wait

    def complete_json(self, system: str, prompt: str) -> dict | list:
        for p in self._live():  # cache hit on any provider wins
            if hasattr(p, "resolve_model") and p.name not in self.dead:
                try:
                    p.resolve_model()
                except Fatal as e:
                    self.dead[p.name] = str(e)
                    continue
                except (RateLimited, requests.RequestException):
                    pass
            path = self._cache_path(p, system, prompt)
            if path and path.exists():
                self.calls["cache_hits"] += 1
                return json.loads(path.read_text())

        errors = 0
        while True:
            live = self._live()
            if not live:
                break
            now = time.time()
            ready = [p for p in live if self._cool_until.get(p.name, 0) <= now]
            if not ready:  # everyone is busy: wait for the first cooldown to end
                time.sleep(max(0.5, min(self._cool_until[p.name] for p in live) - now))
                continue
            p = ready[0]
            if p is not self.providers[0]:
                self.calls["fallbacks"] += 1
            self._pace(p)
            try:
                self.calls["api_calls"] += 1
                data = json.loads(p.complete_json(system, prompt))
                with self._lock:
                    self._strikes[p.name] = 0
                    self.by_provider[p.name] = self.by_provider.get(p.name, 0) + 1
                path = self._cache_path(p, system, prompt)
                if path:
                    path.write_text(json.dumps(data))
                return data
            except Fatal as e:
                log.error("%s unusable, disabling it for this run: %s", p.name, e)
                self.dead[p.name] = str(e)
            except RateLimited:
                wait = self._cool(p)
                log.warning("%s busy, cooling %.0fs", p.name, wait)
            except (Retryable, requests.RequestException, json.JSONDecodeError, KeyError, IndexError) as e:
                errors += 1
                log.warning("%s failed (%d): %s", p.name, errors, e)
                self._cool(p)
                if errors >= self.max_retries * len(self.providers):
                    break
        raise RuntimeError(f"all providers failed {self.dead or ''}")
