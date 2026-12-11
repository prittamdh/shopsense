"""A small, provider-agnostic tool-calling agent.

Instead of each vendor's function-calling format, the model answers in JSON every step:
  {"thought": "...", "tool": "<name>", "args": {...}}   -> we run the tool, append the result
  {"thought": "...", "final": "...", "cited_uids": [...]} -> done
This works the same on Gemini, Groq and NVIDIA, is easy to log and replay, and the
trace is what the eval suite scores (tool choice, steps, grounding).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

from shopsense.agent.tools import Toolbox
from shopsense.llm import LLM

SYSTEM_TMPL = """You are ShopSense, a shopping assistant for Indian D2C electronics stores (prices in INR).
You can call these tools:
{tools}

Each turn, reply with ONE JSON object:
- to call a tool: {{"thought": "why", "tool": "name", "args": {{...}}}}
- to finish: {{"thought": "why", "final": "answer for the user", "cited_uids": ["store:id", ...]}}

Rules:
- Every product you mention in "final" must come from a tool result in this conversation; list its uid in cited_uids.
- Turn budgets, features and categories into search filters (e.g. "under 3k" -> max_price 3000, ANC -> anc true).
- Categories: tws_earbuds, neckband, wired_earphones, headphones, speaker, soundbar, smartwatch, fitness_band,
  smart_glasses, smart_ring, power_bank, charger, cable, car_accessory, mouse, keyboard, usb_hub, other.
- Use compare when the user wants a comparison, price_history for "is this a good deal", alternatives for other brands.
- If nothing fits, say so and suggest the closest options. At most {max_steps} tool calls."""


@dataclass
class Step:
    thought: str
    tool: str | None = None
    args: dict | None = None
    result: dict | None = None
    ms: int = 0


@dataclass
class AgentResult:
    final: str
    cited_uids: list[str]
    steps: list[Step] = field(default_factory=list)
    stopped_reason: str = "final"

    @property
    def tools_used(self) -> list[str]:
        return [s.tool for s in self.steps if s.tool]


def _clip(obj, limit: int = 3500) -> str:
    s = json.dumps(obj, ensure_ascii=False)
    return s if len(s) <= limit else s[:limit] + '..."(truncated)"'


def run_agent(question: str, tools: Toolbox, llm: LLM, max_steps: int = 5,
              history: list[dict] | None = None) -> AgentResult:
    system = SYSTEM_TMPL.format(tools=json.dumps(tools.SPECS, indent=1), max_steps=max_steps)
    transcript = list(history or []) + [{"role": "user", "content": question}]
    steps: list[Step] = []
    seen_uids: set[str] = set()
    for _ in range(max_steps + 1):
        prompt = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in transcript)
        t0 = time.time()
        msg = llm.complete_json(system, prompt)
        if not isinstance(msg, dict):
            msg = {"thought": "invalid reply", "final": str(msg)}
        if "final" in msg or len([s for s in steps if s.tool]) >= max_steps:
            cited = [u for u in msg.get("cited_uids", []) if u in seen_uids]
            final = msg.get("final") or "I ran out of steps; here is what I found so far."
            reason = "final" if "final" in msg else "max_steps"
            steps.append(Step(msg.get("thought", ""), ms=int((time.time() - t0) * 1000)))
            return AgentResult(final, cited, steps, reason)
        name, args = msg.get("tool"), msg.get("args") or {}
        result = tools.call(name, args)
        seen_uids |= _uids_in(result)
        steps.append(Step(msg.get("thought", ""), name, args, result, int((time.time() - t0) * 1000)))
        transcript.append({"role": "assistant", "content": json.dumps({"tool": name, "args": args})})
        transcript.append({"role": "tool", "content": f"{name} -> {_clip(result)}"})
    return AgentResult("I couldn't finish that request.", [], steps, "loop_guard")


def _uids_in(obj) -> set[str]:
    out = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "uid" and isinstance(v, str):
                out.add(v)
            else:
                out |= _uids_in(v)
    elif isinstance(obj, list):
        for v in obj:
            out |= _uids_in(v)
    return out
