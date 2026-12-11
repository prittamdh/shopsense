"""Normalized catalog schema shared by every stage of the pipeline."""
from __future__ import annotations

from datetime import datetime
from pydantic import BaseModel, Field


class Variant(BaseModel):
    variant_id: str
    title: str
    sku: str | None = None
    price: float
    compare_at_price: float | None = None
    available: bool = True
    options: dict[str, str] = Field(default_factory=dict)


class Product(BaseModel):
    uid: str                      # "<store>:<shopify product id>"
    store: str
    product_id: str
    handle: str
    url: str
    title: str
    vendor: str | None = None
    product_type: str | None = None
    tags: list[str] = Field(default_factory=list)
    description: str = ""         # HTML stripped to plain text
    image: str | None = None
    variants: list[Variant]
    min_price: float
    max_price: float
    max_discount_pct: float | None = None
    in_stock: bool
    published_at: datetime | None = None
    updated_at: datetime | None = None
    scraped_at: datetime
