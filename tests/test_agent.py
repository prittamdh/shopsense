import json

from shopsense.agent.loop import run_agent
from shopsense.agent.tools import Toolbox
from shopsense.llm import LLM
from tests.test_search import searcher


class ScriptedAgent:
    """Plays back a fixed sequence of JSON replies and records prompts."""
    name, model = "script", "s"

    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def complete_json(self, system, prompt):
        self.prompts.append(prompt)
        return json.dumps(self.replies.pop(0))


def test_agent_searches_compares_and_cites_only_seen_products(tmp_path):
    script = ScriptedAgent([
        {"thought": "find anc earbuds", "tool": "search_products",
         "args": {"query": "anc earbuds", "filters": {"anc": True, "max_price": 4000}}},
        {"thought": "compare top two", "tool": "compare", "args": {"uids": ["a", "d"]}},
        {"thought": "done", "final": "Airdopes 423 ANC (₹1999) is cheaper than Noise Buds ANC.",
         "cited_uids": ["a", "d", "made-up"]},
    ])
    r = run_agent("anc earbuds under 4000, compare", Toolbox(searcher(), tmp_path), LLM([script], cache_dir=None))
    assert r.tools_used == ["search_products", "compare"]
    assert r.cited_uids == ["a", "d"]          # hallucinated uid dropped
    assert "compare -> " in script.prompts[-1]  # tool results fed back


def test_tool_errors_are_returned_to_model(tmp_path):
    script = ScriptedAgent([
        {"thought": "x", "tool": "get_product", "args": {"uid": "nope"}},
        {"thought": "x", "tool": "fly_to_moon", "args": {}},
        {"thought": "give up", "final": "Not found."},
    ])
    r = run_agent("q", Toolbox(searcher(), tmp_path), LLM([script], cache_dir=None))
    assert "error" in r.steps[0].result and "unknown tool" in r.steps[1].result["error"]


def test_step_budget_enforced(tmp_path):
    loop = [{"thought": "again", "tool": "search_products", "args": {"query": "speaker"}}] * 10
    r = run_agent("q", Toolbox(searcher(), tmp_path), LLM([ScriptedAgent(loop)], cache_dir=None), max_steps=3)
    assert len(r.tools_used) == 3 and r.stopped_reason == "max_steps"


def test_alternatives_exclude_same_store(tmp_path):
    out = Toolbox(searcher(), tmp_path).alternatives("a", max_price=5000)
    assert all(x["store"] != "boat" for x in out["alternatives"])
