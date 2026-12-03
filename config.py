"""Central configuration: metal metadata, units, colors, forecast settings, secrets.

Everything that describes *what* a metal is (benchmark, venue, quote unit, API
symbols, chart color) lives here so the data, model and UI layers never
hardcode metal-specific details.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Optional

import streamlit as st

FILES_VERSION = "2026-12-02d"   # must match app.py; all four .py files ship together

APP_DIR = os.path.dirname(os.path.abspath(__file__))
PLACEHOLDER_MARKERS = ("your-", "your_", "<", "changeme", "xxxx", "hf_...")


def _load_env_file() -> dict[str, Any]:
    """Load `.env` from the app folder (not the shell's cwd) and report what happened."""
    path = os.path.join(APP_DIR, ".env")
    status: dict[str, Any] = {"path": path, "exists": os.path.isfile(path), "loaded": False,
                              "dotenv_installed": True, "warning": None}
    if os.path.isfile(path + ".txt") and not status["exists"]:
        status["warning"] = ("found '.env.txt' but no '.env': Windows added a hidden .txt extension. "
                             "Rename it to exactly '.env'.")
    try:
        from dotenv import load_dotenv
    except ImportError:
        status["dotenv_installed"] = False
        status["warning"] = status["warning"] or ("python-dotenv is not installed, so .env is ignored: "
                                                 "python -m pip install -r requirements.txt")
        return status
    if status["exists"]:
        status["loaded"] = bool(load_dotenv(path, override=False))
    return status


ENV_FILE_STATUS = _load_env_file()

# --------------------------------------------------------------------------- #
# Units
# --------------------------------------------------------------------------- #
TROY_OZ_KG = 0.0311034768
POUND_KG = 0.45359237
METRIC_TON_KG = 1000.0


class Unit:
    USD_MT = "USD/MT"
    USD_OZT = "USD/troy oz"
    USD_LB = "USD/lb"
    USD_KG = "USD/kg"


# kilograms contained in one quote unit (price-per-unit -> price-per-kg)
KG_PER_UNIT: dict[str, float] = {
    Unit.USD_MT: METRIC_TON_KG,
    Unit.USD_OZT: TROY_OZ_KG,
    Unit.USD_LB: POUND_KG,
    Unit.USD_KG: 1.0,
}

# Unit strings a provider may return -> our Unit constants (matched upper-case).
PROVIDER_UNIT_ALIASES: dict[str, str] = {
    "OUNCE": Unit.USD_OZT, "OZ": Unit.USD_OZT, "TROY_OUNCE": Unit.USD_OZT, "TROY OUNCE": Unit.USD_OZT,
    "TOZ": Unit.USD_OZT, "OZT": Unit.USD_OZT,
    "POUND": Unit.USD_LB, "LB": Unit.USD_LB, "LBS": Unit.USD_LB,
    "TONNE": Unit.USD_MT, "TON": Unit.USD_MT, "MT": Unit.USD_MT, "METRIC_TON": Unit.USD_MT,
    "METRIC TON": Unit.USD_MT,
    "KILOGRAM": Unit.USD_KG, "KG": Unit.USD_KG,
}


class DisplayMode:
    INDEXED = "Indexed (Base-100 at forecast start)"
    NATIVE = "Native quote units"
    USD_KG = "Normalized USD/kg"

    ALL = (INDEXED, NATIVE, USD_KG)


# --------------------------------------------------------------------------- #
# Metal metadata
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class MetalSpec:
    key: str
    name: str
    benchmark: str            # human-readable benchmark description
    venue: str                # LME / LBMA / LPPM / OTC
    native_unit: str          # Unit.USD_MT or Unit.USD_OZT (what the UI shows)
    color: str                # fixed hex color, never derived from list order
    # Primary provider: Metal Sentinel (RapidAPI). None = not covered.
    sentinel_symbol: Optional[str]
    sentinel_default_unit: str  # assumed unit if a response omits `unit`
    # Secondary provider: Metals-API style (optional, only used if METALS_API_KEY set)
    api_symbol: str
    api_unit: str
    api_inverted: bool        # True if API returns "metal per 1 USD"
    reference_anchor: float   # illustrative level for synthetic reference series
    reference_daily_vol: float
    optional: bool = False    # optional metals are off unless toggled on
    chem_symbol: str = ""     # element symbol shown on roster cards (Ni, Pt, ...)


# Project scope: 7 metals. Metal Sentinel symbols used: AU, PT, RH, NI, PB, ZN.
# Metal Sentinel does NOT cover tin: tin uses the secondary provider when one is
# configured, otherwise it shows as REFERENCE with an explanatory message.
#
# Verified live on 2026-12-02: quotes report unit "OUNCE" for AU/PT/RH and "POUND"
# for NI/ZN/PB. History rows carry an empty unit and mid/open/close = 0, with the
# price in bid/ask; the unit is then taken from one quote call and remembered.
# History for NI/ZN/PB currently fails on the provider side, so those metals
# build their history from one saved quote per day until the endpoint recovers.
#
# `reference_anchor` values are illustrative levels for the offline synthetic
# series only (and a loose unit sanity check). They are NOT market quotes.
METALS: dict[str, MetalSpec] = {
    "nickel": MetalSpec(
        key="nickel", name="Nickel", benchmark="LME Nickel Official Cash",
        venue="LME", native_unit=Unit.USD_MT, color="#5BC0EB",
        sentinel_symbol="NI", sentinel_default_unit=Unit.USD_LB,
        api_symbol="NI", api_unit=Unit.USD_MT, api_inverted=True,
        reference_anchor=16_000.0, reference_daily_vol=0.020,
        chem_symbol="Ni",
    ),
    "platinum": MetalSpec(
        key="platinum", name="Platinum", benchmark="LBMA/LPPM Platinum Price (spot)",
        venue="LBMA / LPPM", native_unit=Unit.USD_OZT, color="#7383F2",
        sentinel_symbol="PT", sentinel_default_unit=Unit.USD_OZT,
        api_symbol="XPT", api_unit=Unit.USD_OZT, api_inverted=True,
        reference_anchor=1_000.0, reference_daily_vol=0.017,
        chem_symbol="Pt",
    ),
    "tin": MetalSpec(
        key="tin", name="Tin", benchmark="LME Tin Official Cash",
        venue="LME", native_unit=Unit.USD_MT, color="#1FA88C",
        sentinel_symbol=None, sentinel_default_unit=Unit.USD_MT,
        api_symbol="TIN", api_unit=Unit.USD_MT, api_inverted=True,
        reference_anchor=30_000.0, reference_daily_vol=0.018,
        chem_symbol="Sn",
    ),
    "zinc": MetalSpec(
        key="zinc", name="Zinc", benchmark="LME Zinc Official Cash",
        venue="LME", native_unit=Unit.USD_MT, color="#D47A22",
        sentinel_symbol="ZN", sentinel_default_unit=Unit.USD_LB,
        api_symbol="ZNC", api_unit=Unit.USD_MT, api_inverted=True,
        reference_anchor=2_800.0, reference_daily_vol=0.015,
        chem_symbol="Zn",
    ),
    "lead": MetalSpec(
        key="lead", name="Lead", benchmark="LME Lead Official Cash",
        venue="LME", native_unit=Unit.USD_MT, color="#C65BCF",
        sentinel_symbol="PB", sentinel_default_unit=Unit.USD_LB,
        api_symbol="LEAD", api_unit=Unit.USD_MT, api_inverted=True,
        reference_anchor=2_000.0, reference_daily_vol=0.014,
        chem_symbol="Pb",
    ),
    "rhodium": MetalSpec(
        key="rhodium", name="Rhodium", benchmark="OTC dealer reference (spot)",
        venue="OTC / dealer", native_unit=Unit.USD_OZT, color="#E2416A",
        sentinel_symbol="RH", sentinel_default_unit=Unit.USD_OZT,
        api_symbol="XRH", api_unit=Unit.USD_OZT, api_inverted=True,
        reference_anchor=5_000.0, reference_daily_vol=0.025,
        chem_symbol="Rh",
    ),
    "gold": MetalSpec(
        key="gold", name="Gold", benchmark="LBMA Gold Price (spot)",
        venue="LBMA", native_unit=Unit.USD_OZT, color="#E5C158",
        sentinel_symbol="AU", sentinel_default_unit=Unit.USD_OZT,
        api_symbol="XAU", api_unit=Unit.USD_OZT, api_inverted=True,
        reference_anchor=2_500.0, reference_daily_vol=0.009,
        chem_symbol="Au",
    ),
}

# Metal colors (Nordlys dark), fixed per metal so they never shift with filters.
# Validated on the #0F1522 chart surface with the dataviz palette validator:
# adjacent-pair CVD separation >= 12.8 (target 8), all-pairs normal-vision
# separation >= 15.1, all >= 3:1 contrast. Gold #E5C158 and Nickel #5BC0EB are
# the Nordlys brand tones and sit above the validator's lightness band by choice;
# every metal is always shown with its name, so identity never relies on color.

CORE_METALS: tuple[str, ...] = tuple(k for k, m in METALS.items() if not m.optional)
OPTIONAL_METALS: tuple[str, ...] = tuple(k for k, m in METALS.items() if m.optional)

# --------------------------------------------------------------------------- #
# Forecast / data settings
# --------------------------------------------------------------------------- #
FORECAST_HORIZON = 30                 # steps
FORECAST_FREQ = "B"                   # business days; metals don't trade weekends
QUANTILES: tuple[float, ...] = (0.10, 0.25, 0.50, 0.75, 0.90)
CONTEXT_LENGTH = 512                  # max history points sent to the model
HISTORY_LOOKBACK_DAYS = 730           # calendar days requested from the API
BACKTEST_ORIGINS = 4                  # rolling-origin evaluation windows
MIN_CONTEXT_POINTS = 60

CACHE_TTL_SECONDS = 3600
DEGRADED_RETRY_SECONDS = 300          # retry CACHED/REFERENCE results after 5 min
HTTP_TIMEOUT_SECONDS = 20
FRED_CONNECT_TIMEOUT = 5              # seconds; FRED is skipped quickly when unreachable
FRED_READ_TIMEOUT = 10
API_MAX_SPAN_DAYS = 365               # Metals-API: max days per timeseries request
DISK_CACHE_DIR = os.path.join(APP_DIR, ".data_cache")   # always next to app.py, whatever the cwd

# Metal Sentinel (RapidAPI free tier: 7,500 requests/month, 60/minute)
SENTINEL_HOST = "metal-sentinel.p.rapidapi.com"
# Verified against the live RapidAPI gateway on 2026-12-02: no "/api" prefix there.
SENTINEL_HISTORY_PATH = "/metal-history"
SENTINEL_QUOTE_PATH = "/metal-quote"
# Backup only: 5 anchor prices (now, 30d, 60d, 1y, 5y). Verified 2026-12-02: returns
# data for AU and PT; RH/NI/ZN/PB answer "no rows", tin is not a valid symbol.
SENTINEL_POINTS_PATH = "/historical-points"
SENTINEL_ANCHOR_KEYS = ("fiveYear", "oneYear", "sixtyDay", "thirtyDay", "now")
MIN_ANCHOR_POINTS = 3                  # fewer real anchors than this = not usable
SENTINEL_CURRENCY = "USD"
SENTINEL_WINDOW_DAYS = 30             # /api/metal-history returns max 30 rows per call
SENTINEL_OVERLAP_DAYS = 5             # re-pull recent days to catch late revisions
SENTINEL_MAX_PER_MINUTE = 50          # stay under the 60/min plan limit
SENTINEL_DAILY_BUDGET = 230           # ~6,900/month, under the 7,500 free quota
SENTINEL_RESERVED_HEADROOM = 10       # per-minute calls kept free for other metals' newest data
SENTINEL_UNIT_SANITY_FACTOR = 8.0     # converted price must be within 1/8..8x the anchor

TIMESTRAL_MODEL_NAME = "timestral-28m"            # engine label shown in the UI
TIMESTRAL_HF_MODEL_ID = "mistralai/Timestral-28M"  # Hugging Face checkpoint, run locally
MAX_PEER_METALS = 6                               # other metals used as past covariates
PEER_FFILL_LIMIT = 5                              # business days a peer price may be carried forward


# --------------------------------------------------------------------------- #
# Macro covariates (FRED daily series; keyless CSV export, or FRED API if a key is set)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class MacroSpec:
    key: str
    fred_id: str
    name: str
    transform: str      # "log" for price/index levels, "level" for rates/spreads
    why: str            # one-line rationale shown in the UI


MACRO_SERIES: dict[str, MacroSpec] = {
    "usd_broad": MacroSpec("usd_broad", "DTWEXBGS", "Nominal Broad U.S. Dollar Index", "log",
                           "metals are USD-priced; a stronger dollar tends to weigh on prices"),
    "ust10y": MacroSpec("ust10y", "DGS10", "10-Year Treasury yield", "level",
                        "opportunity cost of holding non-yielding precious metals"),
    "curve_10y2y": MacroSpec("curve_10y2y", "T10Y2Y", "10Y-2Y Treasury spread", "level",
                             "growth/recession signal for industrial demand"),
    "breakeven10y": MacroSpec("breakeven10y", "T10YIE", "10-Year breakeven inflation", "level",
                              "inflation expectations (gold, platinum group)"),
    "wti": MacroSpec("wti", "DCOILWTICO", "WTI crude oil", "log",
                     "energy cost of smelting/refining; broad commodity cycle"),
    "usdcny": MacroSpec("usdcny", "DEXCHUS", "Chinese yuan per U.S. dollar", "log",
                        "China is the largest consumer of base metals"),
    "vix": MacroSpec("vix", "VIXCLS", "CBOE VIX volatility index", "log",
                     "risk sentiment: safe-haven vs. cyclical demand"),
}
MACRO_TTL_SECONDS = 6 * 3600          # FRED daily series update once a day
MACRO_FFILL_LIMIT = 7                 # business days a macro value may be carried forward
MACRO_MIN_COVERAGE = 0.6              # share of context days a macro series must cover
FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
FRED_API_URL = "https://api.stlouisfed.org/fred/series/observations"


# --------------------------------------------------------------------------- #
# Nordlys design tokens (dark enterprise UI). Used by app.py CSS and Plotly.
# --------------------------------------------------------------------------- #
NORDLYS: dict[str, str] = {
    "canvas": "#0A0E17",          # page background
    "elevated": "#0F1522",        # sidebar, header, dialogs, chart plot area
    "surface": "#131B2B",         # cards, inputs, metrics, tooltips
    "border": "#232D42",          # 1px hairlines and dividers
    "grid": "#1E293B",            # chart gridlines
    "text": "#F3F6FA",
    "muted": "#8B98B0",
    "primary": "#23865F",         # primary CTA, active highlights
    "primary_hover": "#2EA073",
    "on_primary": "#FFFFFF",
    "secondary": "#1B2436",       # secondary buttons, neutral badges
    "secondary_border": "#2D3A54",
    "radius": "6px",
    "font": "Inter",
    "font_url": "https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap",
}

# Data-status badge colors: (background, border, text)
STATUS_COLORS: dict[str, tuple[str, str, str]] = {
    "live": ("#23865F", "#2EA073", "#FFFFFF"),          # Nordlys emerald
    "cached": ("#B9770E", "#D4AF37", "#FFFFFF"),        # warm amber
    "anchors": ("#3A2A12", "#B9770E", "#E8C27A"),       # amber outline: interpolated backup
    "reference": ("#2D3A54", "#3A4966", "#C9D3E3"),     # muted slate
    "missing": ("#3A1C24", "#7A2E3D", "#F2A7B4"),       # muted rose
}


def quantile_label(q: float) -> str:
    return f"p{int(round(q * 100))}"


# --------------------------------------------------------------------------- #
# Secrets
# --------------------------------------------------------------------------- #
def _is_placeholder(value: str) -> bool:
    v = value.strip().lower()
    return any(v.startswith(m) or v == m for m in PLACEHOLDER_MARKERS)


def secret_info(name: str) -> dict[str, Any]:
    """Where a secret comes from, without revealing it: source, present, placeholder."""
    try:
        value = st.secrets.get(name)
        if value not in (None, ""):
            value = str(value)
            return {"name": name, "source": ".streamlit/secrets.toml", "present": True,
                    "placeholder": _is_placeholder(value), "value": value}
    except Exception:
        pass
    value = os.getenv(name)
    if value not in (None, ""):
        src = ".env" if ENV_FILE_STATUS.get("loaded") else "environment variable"
        return {"name": name, "source": src, "present": True,
                "placeholder": _is_placeholder(value), "value": value}
    return {"name": name, "source": None, "present": False, "placeholder": False, "value": None}


def get_secret(name: str, default: Optional[str] = None) -> Optional[str]:
    """secrets.toml first, then environment / .env. Placeholder values count as missing."""
    info = secret_info(name)
    if info["present"] and not info["placeholder"]:
        return info["value"]
    return default


def describe_missing_secret(name: str) -> str:
    """Exact, user-facing reason a secret is unusable."""
    info = secret_info(name)
    if info["present"] and info["placeholder"]:
        return f"{name} in {info['source']} still has the example placeholder value; paste your real key"
    where = [".streamlit/secrets.toml", f".env ({ENV_FILE_STATUS['path']}"
             + (", file not found)" if not ENV_FILE_STATUS["exists"] else ", loaded)"), "environment variables"]
    msg = f"{name} not found in " + ", ".join(where)
    if ENV_FILE_STATUS.get("warning"):
        msg += f". Note: {ENV_FILE_STATUS['warning']}"
    return msg


def sentinel_settings() -> dict[str, Optional[str]]:
    host = get_secret("METAL_SENTINEL_HOST", SENTINEL_HOST)
    return {
        "api_key": get_secret("METAL_SENTINEL_API_KEY"),
        "host": host,
        # override only for testing against a mock or an internal proxy
        "base_url": get_secret("METAL_SENTINEL_BASE_URL", f"https://{host}"),
        "history_path": get_secret("METAL_SENTINEL_HISTORY_PATH", SENTINEL_HISTORY_PATH),
        "quote_path": get_secret("METAL_SENTINEL_QUOTE_PATH", SENTINEL_QUOTE_PATH),
        "points_path": get_secret("METAL_SENTINEL_POINTS_PATH", SENTINEL_POINTS_PATH),
    }


def metals_api_settings() -> dict[str, Optional[str]]:
    return {
        "base_url": get_secret("METALS_API_BASE_URL", "https://metals-api.com/api"),
        "api_key": get_secret("METALS_API_KEY"),
    }


def fred_settings() -> dict[str, Any]:
    return {
        "api_key": get_secret("FRED_API_KEY"),                      # optional; CSV export needs none
        "csv_url": get_secret("FRED_CSV_URL", FRED_CSV_URL),        # override only for testing
        "api_url": get_secret("FRED_API_URL", FRED_API_URL),
        "enabled": str(get_secret("MACRO_COVARIATES", "true")).lower() not in ("0", "false", "no"),
    }


def timestral_settings() -> dict[str, Any]:
    """Local Hugging Face model settings (no remote endpoint)."""
    return {
        "model_id": get_secret("TIMESTRAL_MODEL_ID", TIMESTRAL_HF_MODEL_ID),
        "device": get_secret("TIMESTRAL_DEVICE", "auto"),          # auto | cpu | cuda | mps
        "hf_token": get_secret("HF_TOKEN"),                         # only if the repo needs auth
        "cache_dir": get_secret("TIMESTRAL_CACHE_DIR"),             # optional HF cache location
        "local_files_only": str(get_secret("TIMESTRAL_LOCAL_FILES_ONLY", "false")).lower()
                            in ("1", "true", "yes"),
        # false = never show the random-walk baseline; show the Timestral error instead
        "allow_fallback": str(get_secret("TIMESTRAL_ALLOW_FALLBACK", "true")).lower()
                          not in ("0", "false", "no"),
    }
