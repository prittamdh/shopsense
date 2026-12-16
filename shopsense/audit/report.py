"""Render a store's audit JSON as a standalone, shareable HTML page."""
from __future__ import annotations

from html import escape

CSS = """
:root{--bg:#f7f7f5;--panel:#fff;--ink:#1c1c1a;--muted:#6b6b66;--line:#e4e3df;--accent:#2f5bd3;--good:#1d7a46;--warn:#b26a00;--bad:#b3261e;--chip:#eef1fb}
@media(prefers-color-scheme:dark){:root{--bg:#141413;--panel:#1e1e1c;--ink:#ecebe7;--muted:#9b9a94;--line:#30302d;--accent:#7c9bff;--good:#5cc98a;--warn:#e0a040;--bad:#f2867c;--chip:#262b3d}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 system-ui,-apple-system,Segoe UI,sans-serif}
main{max-width:900px;margin:auto;padding:28px 18px 60px}h1{font-size:26px;margin:0 0 4px}h2{font-size:18px;margin:32px 0 10px}
.muted{color:var(--muted)}.small{font-size:13px}
.hero{display:flex;gap:20px;align-items:center;flex-wrap:wrap;background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:18px 20px;margin-top:18px}
.score{font-size:44px;font-weight:800;line-height:1}.score small{font-size:16px;color:var(--muted);font-weight:500}
.tiles{display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:12px}
.tile{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:14px}
.tile b{display:block;font-size:24px}.tile span{color:var(--muted);font-size:13px}
.good{color:var(--good)}.warn{color:var(--warn)}.bad{color:var(--bad)}
table{width:100%;border-collapse:collapse;background:var(--panel);border:1px solid var(--line);border-radius:12px;overflow:hidden;font-size:14px}
th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--line);vertical-align:top}th{color:var(--muted);font-weight:600;font-size:13px}
.chip{display:inline-block;background:var(--chip);border-radius:6px;padding:1px 7px;margin:2px 4px 2px 0;font-size:12px}
ul{padding-left:20px}.cta{background:var(--panel);border:1px solid var(--accent);border-radius:12px;padding:16px 18px;margin-top:28px}
"""


def _cls(pct: float, warn: float, bad: float) -> str:
    return "bad" if pct >= bad else "warn" if pct >= warn else "good"


def _tile(value: str, label: str, cls: str = "") -> str:
    return f'<div class="tile"><b class="{cls}">{escape(value)}</b><span>{escape(label)}</span></div>'


def render(a: dict, demo_url: str = "") -> str:
    c, name = a["checks"], escape(a["name"])
    s = a.get("search")
    score = c["score"]
    tiles = [
        _tile(f'{c["products"]:,}', "products checked"),
        _tile(f'{c["no_category"]["pct"]:g}%', "have no product category", _cls(c["no_category"]["pct"], 10, 40)),
        _tile(f'{c["hidden_specs"]["pct"]:g}%', "of key specs appear only in titles or descriptions",
              _cls(c["hidden_specs"]["pct"], 40, 70)),
        _tile(f'{c["duplicates"]["extra_listings"]:,}', "extra listings of the same product",
              _cls(c["duplicates"]["pct"], 5, 15)),
        _tile(f'{c["thin_description"]["pct"]:g}%', "have little or no description", _cls(c["thin_description"]["pct"], 15, 40)),
        _tile(f'{c["long_titles"]["pct"]:g}%', "titles over 90 characters", _cls(c["long_titles"]["pct"], 20, 50)),
    ]
    out = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
           f"<title>{name} catalog health report</title><style>{CSS}</style></head><body><main>",
           f"<h1>{name}: catalog and search health</h1>",
           f"<div class='muted small'>From {escape(a['base_url'])}'s public product feed, {escape(a['date'])}. "
           "Automated analysis by ShopSense; no private data used.</div>",
           f"<div class='hero'><div class='score {_cls(100 - score, 30, 50)}'>{score}<small>/100</small></div>"
           f"<div><b>Catalog health score</b><div class='muted small'>Weighted from category coverage, filterable specs, "
           "descriptions, duplicate listings, title length and images.</div></div></div>"]
    if s and s.get("queries"):
        k, ss = s["summary"]["keyword"], s["summary"]["shopsense"]
        out.append(f"<h2>How shoppers' searches go</h2><p>We ran {s['queries']} everyday shopper queries, including Hinglish "
                   "ones, against this catalog two ways: a simulated keyword search (every word must match, the way basic "
                   "store search works) and ShopSense's AI search over the same products. The baseline is a simulation, "
                   "not this store's live search, which may use a search app.</p><div class='tiles'>"
                   + _tile(f"{k['zero_results_pct']}%", "of queries get zero results (simulated keyword search)", _cls(k["zero_results_pct"], 20, 40))
                   + _tile(f"{k['useful_pct']}%", "get at least one right product (keyword)", _cls(100 - k["useful_pct"], 30, 50))
                   + _tile(f"{ss['useful_pct']}%", "get at least one right product (AI search)", _cls(100 - ss["useful_pct"], 30, 50))
                   + _tile(f"{k['precision@5']:.2f} → {ss['precision@5']:.2f}", "precision@5, keyword → AI search")
                   + "</div>")
        rows = sorted(s["rows"], key=lambda r: (r["keyword"]["relevant"] - r["shopsense"]["relevant"]))[:10]
        out.append("<p class='small muted'>Biggest gaps (relevant results in the top 5):</p><table><tr><th>Shopper types</th>"
                   "<th>Keyword search</th><th>AI search</th></tr>")
        for r in rows:
            kw, ai = r["keyword"], r["shopsense"]
            kw_txt = "no results" if kw["results"] == 0 else f"{kw['relevant']}/5 relevant"
            out.append(f"<tr><td>“{escape(r['q'])}”</td><td class='{'bad' if kw['relevant'] == 0 else ''}'>{kw_txt}</td>"
                       f"<td>{ai['relevant']}/5 relevant<div class='small muted'>{escape(ai['top'][0]) if ai['top'] else ''}</div></td></tr>")
        out.append("</table><p class='small muted'>The keyword baseline is generous: filler words are removed and the price "
                   "limit is applied for it. Relevance is judged from each product's extracted specs.</p>")
    out.append("<h2>What we found in the catalog</h2><div class='tiles'>" + "".join(tiles) + "</div>")
    issues = []
    if c["no_category"]["count"]:
        ex = "".join(f"<span class='chip'>{escape(t[:60])}</span>" for t in c["no_category"]["examples"])
        issues.append(f"<li><b>{c['no_category']['count']:,} products have no product type.</b> Collection pages, filters and "
                      f"search facets can't place them. AI tagged all of them into a clean taxonomy. <div>{ex}</div></li>")
    for cat, labels in c["fragmented_categories"][:3]:
        chips = "".join(f"<span class='chip'>{escape(l)} ({n})</span>" for l, n in list(labels.items())[:6])
        issues.append(f"<li><b>{escape(cat.replace('_', ' '))}</b> are filed under {len(labels)} different labels: {chips}</li>")
    hs = c["hidden_specs"]
    if hs["not_filterable"]:
        chips = "".join(f"<span class='chip'>{escape(k)}: {v:,}</span>" for k, v in hs["by_spec"].items())
        issues.append(f"<li><b>{hs['not_filterable']:,} spec values appear only in titles or descriptions</b>, "
                      f"not in product types, tags or variant options, so keyword search and tag-based filters can't use them "
                      f"(the public feed doesn't show metafields). AI extracted them into structured fields. <div>{chips}</div></li>")
    d = c["duplicates"]
    if d["groups"]:
        ex = "".join(f"<li class='small'>{e['count']} listings of “{escape(e['titles'][0][:80])}”</li>"
                     for e in d["examples"][:3])
        issues.append(f"<li><b>{d['groups']:,} products are listed more than once</b> ({d['extra_listings']:,} extra pages, often "
                      f"one per colour). Reviews and ranking signals get split across them.<ul>{ex}</ul></li>")
    if c["long_titles"]["pct"] >= 20:
        issues.append(f"<li><b>{c['long_titles']['pct']:g}% of titles run past 90 characters</b>; they get cut off on mobile "
                      f"and in Google Shopping. <div class='small muted'>e.g. {escape(c['long_titles']['examples'][0][:200])} ({len(c['long_titles']['examples'][0])} characters)</div></li>")
    if c["thin_description"]["pct"] >= 15:
        issues.append(f"<li><b>{c['thin_description']['count']:,} products have little or no description text</b>, "
                      "which hurts SEO and gives search nothing to match.</li>")
    if c["missing_specs"]:
        chips = "".join(f"<span class='chip'>{escape(k)}: {v:,}</span>" for k, v in c["missing_specs"].items())
        issues.append(f"<li>Key specs not stated anywhere on the listing: <div>{chips}</div></li>")
    out.append("<h2>Details</h2><ul>" + "".join(issues) + "</ul>")
    cats = "".join(f"<span class='chip'>{escape(k.replace('_', ' '))}: {v}</span>" for k, v in c["categories"].items())
    out.append(f"<p class='small muted'>AI taxonomy of this catalog: {cats}</p>")
    demo = f" <a href='{escape(demo_url)}'>Try the live demo</a>." if demo_url else ""
    out.append("<div class='cta'><b>What fixing this looks like</b><div class='small'>ShopSense adds AI search that understands "
               "“gym ke liye earbuds 1500 tak”, fills product types and spec filters automatically, and merges duplicate "
               f"listings, as one script tag on a Shopify store, with no catalog migration.{demo}</div></div>")
    out.append("</main></body></html>")
    return "\n".join(out)


def render_index(audits: list[dict]) -> str:
    rows = "".join(f"<tr><td><a href='{escape(a['id'])}'>{escape(a['name'])}</a></td><td>{a['checks']['score']}</td>"
                   f"<td>{a['checks']['products']:,}</td><td>{a['checks']['no_category']['pct']:g}%</td>"
                   f"<td>{a['checks']['hidden_specs']['pct']:g}%</td>"
                   f"<td>{(a.get('search') or {}).get('summary', {}).get('keyword', {}).get('useful_pct', '–')}"
                   f" → {(a.get('search') or {}).get('summary', {}).get('shopsense', {}).get('useful_pct', '–')}</td></tr>"
                   for a in sorted(audits, key=lambda a: a["checks"]["score"]))
    return (f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>D2C catalog health reports</title><style>{CSS}</style></head><body><main><h1>D2C catalog health reports</h1>"
            "<p class='muted'>Automated audits of Indian Shopify D2C stores from their public product feeds.</p>"
            "<table><tr><th>Store</th><th>Score</th><th>Products</th><th>No category</th><th>Specs not filterable</th>"
            f"<th>Queries answered, keyword → AI (%)</th></tr>{rows}</table></main></body></html>")
