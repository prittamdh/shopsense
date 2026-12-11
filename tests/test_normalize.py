from shopsense.scrape.normalize import html_to_text, normalize

RAW = {
    "id": 101, "handle": "airdopes-141", "title": " Airdopes 141 ", "vendor": "boAt",
    "product_type": "True Wireless Earbuds", "tags": ["anc", "tws"],
    "body_html": "<p>42H playback&nbsp;time</p><ul><li>ENx tech</li></ul><script>x()</script>",
    "options": [{"name": "Color"}],
    "images": [{"src": "https://cdn.example/img.jpg"}],
    "variants": [
        {"id": 1, "title": "Black", "option1": "Black", "price": "1299.00",
         "compare_at_price": "4490.00", "available": True},
        {"id": 2, "title": "Blue", "option1": "Blue", "price": "1499.00",
         "compare_at_price": None, "available": False},
        {"id": 3, "title": "Free", "option1": "Free", "price": "0.00", "available": True},
    ],
    "published_at": "2024-01-01T10:00:00+05:30", "updated_at": "2024-06-01T10:00:00+05:30",
}


def test_html_to_text_strips_tags_and_scripts():
    assert html_to_text(RAW["body_html"]) == "42H playback time\nENx tech"


def test_normalize_prices_variants_and_url():
    p = normalize(RAW, "boat", "https://www.boat-lifestyle.com")
    assert p.uid == "boat:101"
    assert p.title == "Airdopes 141"
    assert p.url == "https://www.boat-lifestyle.com/products/airdopes-141"
    assert len(p.variants) == 2          # zero-price variant dropped
    assert (p.min_price, p.max_price) == (1299.0, 1499.0)
    assert p.max_discount_pct == 71.1
    assert p.in_stock is True
    assert p.variants[0].options == {"Color": "Black"}


def test_normalize_returns_none_without_priced_variants():
    assert normalize({**RAW, "variants": []}, "boat", "https://x") is None
