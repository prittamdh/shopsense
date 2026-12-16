"""Turn AI-extracted attributes into catalog fixes a brand can import (Shopify bulk-edit CSV)."""
from __future__ import annotations

import csv
import io

from shopsense.audit.checks import KEY_SPECS
from shopsense.search.docs import SPEC_LABELS

TYPE_NAMES = {"tws_earbuds": "Wireless Earbuds", "neckband": "Neckband Earphones", "wired_earphones": "Wired Earphones",
              "headphones": "Headphones", "speaker": "Bluetooth Speakers", "soundbar": "Soundbars",
              "smartwatch": "Smartwatches", "fitness_band": "Fitness Bands", "smart_glasses": "Smart Glasses",
              "smart_ring": "Smart Rings", "watch_strap": "Watch Straps", "power_bank": "Power Banks",
              "charger": "Chargers", "cable": "Cables", "car_accessory": "Car Accessories", "mouse": "Mice",
              "keyboard": "Keyboards", "usb_hub": "USB Hubs", "microphone": "Microphones", "projector": "Projectors",
              "gaming_accessory": "Gaming Accessories", "other": "Other"}


def spec_tags(p: dict) -> list[str]:
    tags = []
    for f in KEY_SPECS.get(p.get("category"), []):
        v = p.get(f)
        if v in (None, "", False):
            continue
        if f == "anc":
            tags.append("ANC")
        elif f == "bt_calling":
            tags.append("Bluetooth Calling")
        elif f in SPEC_LABELS:
            tags.append(SPEC_LABELS[f].format(v))
    for f in ("gender", "fabric", "fit", "pattern", "material"):
        if isinstance(p.get(f), str):
            tags.append(p[f].title())
    for f in ("skin_type", "concerns", "key_ingredients", "occasion", "room"):
        tags += [str(v).title() for v in (p.get(f) or [])[:3]]
    tags += [f"For {u.title()}" for u in (p.get("use_cases") or [])[:3]]
    return tags


def fixes_csv(store: str, index) -> str:
    """Handle,Title,Current Type,Suggested Type,Suggested Tags,Duplicate Group."""
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["Handle", "Title", "Suggested Type", "Suggested Tags", "Same product as (handles)"])
    for d in index.docs:
        p = d["payload"]
        if p["store"] != store:
            continue
        handle = p["url"].rstrip("/").rsplit("/", 1)[-1]
        g = index.group_of.get(p["uid"])
        same = [index.by_uid[u]["payload"]["url"].rstrip("/").rsplit("/", 1)[-1]
                for u in (index.groups[g] if g is not None else []) if u != p["uid"]]
        w.writerow([handle, p["title"], TYPE_NAMES.get(p["category"], p["category"].replace("_", " ").title()), ", ".join(spec_tags(p)), " ".join(same[:10])])
    return buf.getvalue()
