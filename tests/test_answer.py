import json

from shopsense.llm import LLM
from shopsense.rag.answer import answer
from tests.test_search import searcher


class Scripted:
    name, model = "fake", "f"

    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    def complete_json(self, system, prompt):
        self.prompts.append(prompt)
        return json.dumps(self.reply)


def test_answer_keeps_valid_citations_and_drops_bad_ones():
    llm = LLM([Scripted({"answer": "Airdopes 423 ANC is ₹1999 [1]. Also see [9].", "cited": [1, 9]})], cache_dir=None)
    a = answer("anc earbuds under 3000", searcher(), llm)
    assert a.grounded and "[9]" not in a.text and "[1]" in a.text
    assert a.sources[0]["uid"] == a.retrieved[0].uid


def test_uncited_answer_falls_back_to_listing():
    llm = LLM([Scripted({"answer": "Buy anything, it's great."})], cache_dir=None)
    a = answer("bluetooth speaker", searcher(), llm)
    assert not a.grounded and a.sources and "[1]" in a.text


def test_no_hits_no_llm_call():
    fake = Scripted({})
    a = answer("refrigerator under 100", searcher(), LLM([fake], cache_dir=None))
    assert a.sources == [] and fake.prompts == []
