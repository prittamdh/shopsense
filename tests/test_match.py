import json

import numpy as np

from shopsense.llm import LLM
from shopsense.match.dedupe import Listing, group_listings, normalize_title


def test_normalize_title_strips_channels_colours_and_copy():
    assert normalize_title("NoiseFit Vortex Plus Smart Watch - ABHI Marketplace") == "noisefit vortex plus smart watch"
    assert normalize_title("boAt Stone 900 Deal Stock | 80W Bluetooth Speaker", "boAt") == "stone 900"
    assert normalize_title("Spektra Olive Green ANC - Flipkart Partner Exclusive") == "spektra anc"
    # editions are kept apart: they are separate SKUs with their own design and price
    assert normalize_title("Airdopes Harry Potter Limited Edition") == "airdopes harry potter limited edition"


def L(uid, title, price=1000, stock=True, cat="tws_earbuds", store="boat"):
    return Listing(uid, store, cat, title, normalize_title(title, "boAt"), price, stock)


def test_same_key_groups_and_canonical_is_cheapest_in_stock():
    ls = [L("1", "boAt Stone 900 | 80W", 2999), L("2", "boAt Stone 900 Deal Stock | 80W", 1999),
          L("3", "boAt Stone 900 - ABHI Marketplace", 999, stock=False), L("4", "boAt Stone 1800 | 120W")]
    groups, stats = group_listings(ls)
    g = next(g for g in groups if "1" in g)
    assert g == ["2", "1", "3"] and ["4"] in groups and stats["groups"] == 2


def test_model_numbers_block_merges_even_when_vectors_are_close():
    ls = [L("1", "Airdopes 141"), L("2", "Airdopes 161")]
    vecs = np.array([[1.0, 0.0], [0.999, 0.04]])
    groups, _ = group_listings(ls, vecs)
    assert len(groups) == 2


def test_llm_verifies_ambiguous_pairs():
    class Judge:
        name, model = "j", "j"
        def complete_json(self, system, prompt):
            p = json.loads(prompt)
            return json.dumps({"same": "Pro" not in p["listing_b"]})
    ls = [L("1", "Rockerz 450"), L("2", "Rockerz 450 Wireless Headphone"), L("3", "Rockerz 450 Pro")]
    vecs = np.array([[1.0, 0.0], [0.955, 0.2966], [0.955, 0.2966]])
    groups, stats = group_listings(ls, vecs, LLM([Judge()], cache_dir=None))
    assert sorted(map(sorted, groups)) == [["1", "2"], ["3"]] and stats["llm_merged"] == 1


def test_plus_models_stay_separate():
    assert normalize_title("Noise Buds VS102+ Truly Wireless") != normalize_title("Noise Buds VS102 Truly Wireless")


def test_model_words_block_merges():
    from shopsense.match.dedupe import _numbers_agree
    assert not _numbers_agree("firepods aero lite", "firepods aero luxe")
    assert not _numbers_agree("ninja call pro plus", "ninja call pro")
    assert _numbers_agree("phoenix aura regal", "phoenix aura slate")
