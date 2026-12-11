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


def _check(r: requests.Response) -> None:
    if r.status_code == 429:
        raise RateLimited(r.text[:200])
    if 400 <= r.status_code < 500:
        raise Fatal(f"{r.status_code}: {r.text[:300]}")
    r.raise_for_status()


_SKIP = re.compile(r"preview|exp|tts|image|live|audio|embedding|thinking|learnlm|gemma", re.I)


def pick_gemini_model(model_names: list[str], wanted: str | None = None) -> str:
    """Choose a stable Gemini text model the key can use.

    Model ids get retired, so instead of hard-coding one we ask the API which exist:
    the requested model if available, else the newest stable flash-lite, else flash.
    """
    names = [n.removeprefix("models/") for n in model_names]
    if wanted and wanted in names:
        return wanted

    def version(n: str) -> tuple:
        m = re.search(r"gemini-(\d+(?:\.\d+)?)", n)
        return (float(m.group(1)) if m else 0.0, -len(n))

    for family in ("flash-lite", "flash"):
        cands = [n for n in names if re.fullmatch(rf"gemini-[\d.]+-{family}(-\d+)?", n) and not _SKIP.search(n)]
        if cands:
            return max(cands, key=version)
    raise Fatal(f"no usable Gemini flash model among {names[:20]}")


@dataclass
class Gemini:
    model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite"))
    api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    name: str = "gemini"
    _resolved: bool = False

    def resolve_model(self) -> None:
        if self._resolved:
            return
        r = requests.get("https://generativelanguage.googleapis.com/v1beta/models",
                         params={"pageSize": 1000}, headers={"x-goog-api-key": self.api_key}, timeout=30)
        _check(r)
        usable = [m["name"] for m in r.json().get("models", [])
                  if "generateContent" in m.get("supportedGenerationMethods", [])]
        chosen = pick_gemini_model(usable, self.model)
        if chosen != self.model:
            log.warning("Gemini model %s not available, using %s", self.model, chosen)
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
        _check(r)
        return r.json()["candidates"][0]["content"]["parts"][0]["text"]


@dataclass
class OpenAICompatible:
    """Groq, Mistral, OpenRouter... anything speaking /chat/completions."""
    name: str
    base_url: str
    model: str
    api_key: str

    def complete_json(self, system: str, prompt: str) -> str:
        r = requests.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": self.model, "temperature": 0,
                  "response_format": {"type": "json_object"},
                  "messages": [{"role": "system", "content": system},
                               {"role": "user", "content": prompt}]},
            timeout=120,
        )
        _check(r)
        return r.json()["choices"][0]["message"]["content"]


def default_providers() -> list[Provider]:
    providers: list[Provider] = []
    if os.getenv("GEMINI_API_KEY"):
        providers.append(Gemini())
    if os.getenv("GROQ_API_KEY"):
        providers.append(OpenAICompatible("groq", "https://api.groq.com/openai/v1",
                                          os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
                                          os.environ["GROQ_API_KEY"]))
    return providers


class LLM:
    def __init__(self, providers: list[Provider], cache_dir: Path | None = Path(".cache/llm"),
                 max_retries: int = 4):
        if not providers:
            raise RuntimeError("No LLM provider configured: set GEMINI_API_KEY or GROQ_API_KEY")
        self.providers = providers
        self.cache_dir = cache_dir
        self.max_retries = max_retries
        self.calls = {"cache_hits": 0, "api_calls": 0, "fallbacks": 0}
        self.dead: dict[str, str] = {}  # provider -> fatal error; skipped for the rest of the run
        if cache_dir:
            cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_path(self, key: str) -> Path | None:
        return self.cache_dir / f"{key}.json" if self.cache_dir else None

    def complete_json(self, system: str, prompt: str) -> dict | list:
        for i, p in enumerate(self.providers):
            if p.name in self.dead:
                continue
            key = hashlib.sha256(f"{p.name}:{p.model}\n{system}\n{prompt}".encode()).hexdigest()
            path = self._cache_path(key)
            if path and path.exists():
                self.calls["cache_hits"] += 1
                return json.loads(path.read_text())
            for attempt in range(self.max_retries):
                try:
                    self.calls["api_calls"] += 1
                    data = json.loads(p.complete_json(system, prompt))
                    if path:
                        path.write_text(json.dumps(data))
                    return data
                except Fatal as e:
                    log.error("%s unusable, disabling it for this run: %s", p.name, e)
                    self.dead[p.name] = str(e)
                    break
                except RateLimited:
                    wait = 10 * 2**attempt
                    log.warning("%s rate limited, sleeping %ss", p.name, wait)
                    time.sleep(wait)
                except (requests.RequestException, json.JSONDecodeError, KeyError) as e:
                    log.warning("%s attempt %d failed: %s", p.name, attempt + 1, e)
                    time.sleep(2 * (attempt + 1))
            if i + 1 < len(self.providers):
                self.calls["fallbacks"] += 1
                log.warning("falling back from %s to %s", p.name, self.providers[i + 1].name)
        raise RuntimeError(f"all providers failed {self.dead or ''}")
