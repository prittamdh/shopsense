"""Health check for every configured LLM provider.

    python scripts/check_llms.py            # all providers whose *_API_KEY is set
    python scripts/check_llms.py groq nvidia

For each provider: list models and pick one (same logic as the pipeline), then run one real
extraction on a sample product, bypassing the cache and the router so each provider is tested
on its own. Prints model, latency, whether the reply parsed into the schema, and the error if not.
Exit code 1 if no provider works.
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shopsense.extract.extractor import _parse_items, product_prompt_view, system_prompt  # noqa: E402
from shopsense.llm import RateLimited, default_providers  # noqa: E402

SAMPLE = {"uid": "check:1", "title": "Airdopes 141 ANC TWS Earbuds, 42H Playtime, IPX4, Bluetooth 5.3",
          "product_type": "TWS", "tags": ["earbuds"], "description": "Active noise cancellation up to 32dB. "
          "13mm drivers. ENx tech with 4 mics. 50ms low latency BEAST mode. ASAP charge: 10 min = 75 min.",
          "variants": [{"options": {"Colour": "Black"}}]}
KEYS = {"gemini": "GEMINI_API_KEY", "groq": "GROQ_API_KEY", "nvidia": "NVIDIA_API_KEY", "mistral": "MISTRAL_API_KEY"}


def check(p) -> dict:
    row = {"provider": p.name, "model": "-", "ok": False, "ms": None, "detail": ""}
    t0 = time.time()
    try:
        for attempt in range(3):  # a 429 can just mean the key is busy (e.g. a pipeline run is using it)
            try:
                out = p.complete_json(system_prompt(), json.dumps([product_prompt_view(SAMPLE)]))
                break
            except RateLimited:
                if attempt == 2:
                    raise
                time.sleep(20 * (attempt + 1))
        row["ms"] = round((time.time() - t0) * 1000)
        row["model"] = p.model
        ok, err = _parse_items(json.loads(out), {"check:1"})
        if ok:
            a = ok["check:1"]
            row["ok"] = True
            row["detail"] = f"category={a.category.value} anc={a.anc} battery={a.battery_hours_total}h"
        else:
            row["detail"] = "reply did not fit the schema: " + err.get("check:1", "?")[:120]
    except Exception as e:  # report every failure, keep checking the others
        row["ms"] = round((time.time() - t0) * 1000)
        row["model"] = getattr(p, "model", "-") or "-"
        row["detail"] = f"{type(e).__name__}: {str(e)[:160]}"
        if isinstance(e, RateLimited):
            row["detail"] = "key accepted but rate-limited 3 times (busy or plan limit): " + str(e)[:100]
        tried = getattr(p, "_candidates", None)
        if tried is not None:
            row["detail"] += f" | models still to try: {tried[:5]}"
    return row


def main() -> int:
    wanted = set(sys.argv[1:])
    missing = [n for n, k in KEYS.items() if not os.getenv(k) and (not wanted or n in wanted)]
    providers = [p for p in default_providers() if not wanted or p.name in wanted]
    rows = [check(p) for p in providers]
    print(f"{'provider':9} {'ok':3} {'ms':>6}  {'model':38} detail")
    for r in rows:
        print(f"{r['provider']:9} {'yes' if r['ok'] else 'NO':3} {r['ms'] or 0:>6}  {r['model'][:38]:38} {r['detail']}")
    for n in missing:
        print(f"{n:9} --  {'':>6}  {'(no key set: ' + KEYS[n] + ')':38}")
    summary = os.getenv("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as f:
            f.write("| provider | works | ms | model | detail |\n|---|---|---|---|---|\n")
            for r in rows:
                f.write(f"| {r['provider']} | {'✅' if r['ok'] else '❌'} | {r['ms']} | {r['model']} | {r['detail']} |\n")
            for n in missing:
                f.write(f"| {n} | – | | no key | set the {KEYS[n]} secret |\n")
    return 0 if any(r["ok"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
