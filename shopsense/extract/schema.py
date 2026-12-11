"""Unified taxonomy + typed attributes the LLM must fill for every product.

Stores label categories inconsistently ("TWS", "Wireless Earbuds", blank...), so the
category comes from the model, constrained to this closed list.
"""
from __future__ import annotations

from enum import Enum
from pydantic import BaseModel, Field, field_validator


class Category(str, Enum):
    tws_earbuds = "tws_earbuds"
    neckband = "neckband"
    wired_earphones = "wired_earphones"
    headphones = "headphones"
    speaker = "speaker"
    soundbar = "soundbar"
    smartwatch = "smartwatch"
    fitness_band = "fitness_band"
    smart_glasses = "smart_glasses"
    smart_ring = "smart_ring"
    watch_strap = "watch_strap"
    power_bank = "power_bank"
    charger = "charger"
    cable = "cable"
    car_accessory = "car_accessory"
    mouse = "mouse"
    keyboard = "keyboard"
    usb_hub = "usb_hub"
    microphone = "microphone"
    projector = "projector"
    gaming_accessory = "gaming_accessory"
    other = "other"


class Attributes(BaseModel):
    """Every field optional: null means 'not stated', never a guess."""
    category: Category
    brand_model: str | None = Field(None, description="Short model name, e.g. 'Airdopes 141'")
    battery_hours_total: float | None = Field(None, description="Total playback/usage hours incl. case")
    battery_days: float | None = Field(None, description="Smartwatch battery life in days")
    anc: bool | None = Field(None, description="Active noise cancellation")
    anc_db: float | None = None
    enc_mics: int | None = Field(None, description="Number of mics used for call noise cancellation")
    driver_mm: float | None = None
    bluetooth_version: str | None = None
    latency_ms: float | None = Field(None, description="Low-latency/gaming mode latency")
    ip_rating: str | None = Field(None, description="e.g. IPX5, IP68")
    fast_charge: str | None = Field(None, description="e.g. '10 min = 120 min playback'")
    display_inch: float | None = None
    display_type: str | None = Field(None, description="AMOLED, IPS, TFT...")
    bt_calling: bool | None = None
    output_watts: float | None = Field(None, description="Speaker/soundbar/charger output power")
    capacity_mah: int | None = None
    ports: list[str] = Field(default_factory=list, description="e.g. ['USB-C', 'USB-A']")
    use_cases: list[str] = Field(default_factory=list, description="gym, gaming, calls, travel, office...")
    summary: str = Field(..., description="One factual sentence for search, max 30 words")

    @field_validator("ip_rating")
    @classmethod
    def _norm_ip(cls, v):
        return v.upper().replace(" ", "") if v else v

    @field_validator("bluetooth_version", mode="before")
    @classmethod
    def _norm_bt(cls, v):
        return str(v).lower().replace("bluetooth", "").replace("v", "").strip() if v else None


class Extraction(BaseModel):
    uid: str
    attributes: Attributes
