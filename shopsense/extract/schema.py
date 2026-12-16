"""Unified taxonomy + typed attributes the LLM must fill for every product.

Stores label categories inconsistently ("TWS", "Wireless Earbuds", blank...), so the
category comes from the model, constrained to this closed list.
"""
from __future__ import annotations

from enum import Enum
import re

from pydantic import BaseModel, Field, field_validator, model_validator


def _lenient(cls, data):
    """Models often write '32dB', '42 hours', 'true' or a single string for a list: coerce those
    instead of rejecting the whole product. Unknown keys are dropped."""
    if not isinstance(data, dict):
        return data
    out = {}
    for k, v in data.items():
        f = cls.model_fields.get(k)
        if f is None:
            continue
        ann = str(f.annotation)
        if v is None and "list" in ann:
            v = []
        elif isinstance(v, str) and v.strip().lower() in ("", "null", "none", "n/a", "na", "not stated", "unknown"):
            v = [] if "list" in ann else None
        elif isinstance(v, str) and ("float" in ann or "int" in ann) and "str" not in ann:
            m = re.search(r"-?\d+(?:\.\d+)?", v.replace(",", ""))
            v = (int(float(m.group())) if "int" in ann and "float" not in ann else float(m.group())) if m else None
        elif isinstance(v, str) and "bool" in ann:
            v = {"true": True, "yes": True, "false": False, "no": False}.get(v.strip().lower())
        elif isinstance(v, str) and "list" in ann:
            v = [x.strip() for x in v.split(",") if x.strip()]
        elif isinstance(v, (int, float)) and "str" in ann and "float" not in ann and "int" not in ann:
            v = str(v)
        if k == "category" and isinstance(v, str):
            v = v.strip().lower().replace(" ", "_").replace("-", "_")
        out[k] = v
    return out


class Lenient(BaseModel):
    @model_validator(mode="before")
    @classmethod
    def _coerce(cls, data):
        return _lenient(cls, data)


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


class Attributes(Lenient):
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


# ---- other verticals ------------------------------------------------------------------------
# Sizes and colours are NOT asked of the LLM: they come from Shopify variant options by rule
# (see search.docs.variant_facets), which keeps prompts short and the LLM bill small.

class FashionCategory(str, Enum):
    tshirt = "tshirt"
    shirt = "shirt"
    top = "top"
    kurta = "kurta"
    ethnic_set = "ethnic_set"
    saree = "saree"
    dress = "dress"
    jeans = "jeans"
    trousers = "trousers"
    shorts = "shorts"
    skirt = "skirt"
    jacket = "jacket"
    sweatshirt_hoodie = "sweatshirt_hoodie"
    activewear = "activewear"
    innerwear = "innerwear"
    sleepwear = "sleepwear"
    footwear = "footwear"
    bag = "bag"
    luggage = "luggage"
    jewellery = "jewellery"
    fashion_accessory = "fashion_accessory"
    other = "other"


class FashionAttributes(Lenient):
    category: FashionCategory
    gender: str | None = Field(None, description="men, women, unisex, boys, girls, kids")
    fabric: str | None = Field(None, description="Main material, e.g. cotton, linen, rayon, polyester, leather")
    fit: str | None = Field(None, description="slim, regular, relaxed, oversized, skinny...")
    sleeve: str | None = Field(None, description="half, full, sleeveless, 3/4")
    neck: str | None = None
    pattern: str | None = Field(None, description="solid, printed, striped, checked, embroidered...")
    occasion: list[str] = Field(default_factory=list, description="casual, office, party, festive, wedding, sports, travel")
    summary: str = Field(..., description="One factual sentence for search, max 30 words")


class BeautyCategory(str, Enum):
    face_wash = "face_wash"
    serum = "serum"
    moisturizer = "moisturizer"
    sunscreen = "sunscreen"
    toner_mist = "toner_mist"
    face_mask = "face_mask"
    lip_care = "lip_care"
    eye_care = "eye_care"
    makeup_face = "makeup_face"
    makeup_eyes = "makeup_eyes"
    makeup_lips = "makeup_lips"
    nails = "nails"
    shampoo = "shampoo"
    conditioner = "conditioner"
    hair_oil_serum = "hair_oil_serum"
    hair_styling = "hair_styling"
    body_wash_soap = "body_wash_soap"
    body_lotion = "body_lotion"
    fragrance = "fragrance"
    deodorant = "deodorant"
    shaving_beard = "shaving_beard"
    supplement = "supplement"
    kit_combo = "kit_combo"
    other = "other"


class BeautyAttributes(Lenient):
    category: BeautyCategory
    gender: str | None = Field(None, description="men, women, unisex")
    skin_type: list[str] = Field(default_factory=list, description="oily, dry, combination, sensitive, normal, all")
    hair_type: list[str] = Field(default_factory=list, description="dry, oily, curly, frizzy, colour-treated, all")
    concerns: list[str] = Field(default_factory=list, description="acne, pigmentation, dullness, ageing, hairfall, dandruff, tan...")
    key_ingredients: list[str] = Field(default_factory=list, description="e.g. niacinamide, vitamin c, salicylic acid")
    spf: float | None = None
    size_ml_g: float | None = Field(None, description="Net quantity in ml or g of the main item")
    fragrance_free: bool | None = None
    vegan: bool | None = None
    summary: str = Field(..., description="One factual sentence for search, max 30 words")


class HomeCategory(str, Enum):
    bedsheet_bedding = "bedsheet_bedding"
    mattress_pillow = "mattress_pillow"
    towel_bath = "towel_bath"
    curtain = "curtain"
    rug_carpet = "rug_carpet"
    cushion = "cushion"
    decor = "decor"
    wall_art = "wall_art"
    lighting = "lighting"
    furniture = "furniture"
    storage_organiser = "storage_organiser"
    cookware = "cookware"
    dinnerware = "dinnerware"
    drinkware = "drinkware"
    kitchen_tool = "kitchen_tool"
    kitchen_appliance = "kitchen_appliance"
    home_appliance = "home_appliance"
    cleaning = "cleaning"
    garden = "garden"
    gift_set = "gift_set"
    other = "other"


class HomeAttributes(Lenient):
    category: HomeCategory
    material: str | None = Field(None, description="cotton, stainless steel, ceramic, glass, wood, borosilicate...")
    room: list[str] = Field(default_factory=list, description="bedroom, living, kitchen, bathroom, dining, office, outdoor")
    dimensions: str | None = Field(None, description="As stated, e.g. '90x100 inch', '24 cm'")
    capacity: str | None = Field(None, description="As stated, e.g. '1.5 L', '750 ml', 'serves 4'")
    pieces: int | None = Field(None, description="Number of pieces in a set")
    power_watts: float | None = None
    features: list[str] = Field(default_factory=list, description="Up to 4 stated features: induction safe, dishwasher safe, ...")
    summary: str = Field(..., description="One factual sentence for search, max 30 words")


VERTICALS: dict[str, tuple[type[BaseModel], type[Enum]]] = {
    "electronics": (Attributes, Category),
    "fashion": (FashionAttributes, FashionCategory),
    "beauty": (BeautyAttributes, BeautyCategory),
    "home": (HomeAttributes, HomeCategory),
}
ALL_CATEGORIES = sorted({c.value for _, enum in VERTICALS.values() for c in enum})
