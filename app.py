"""Commodity Forecasting: Timestral-28M 30-day probabilistic outlook, one metal at a time.

User journey:
    0. Landing      "Choose Metal" opens a pop-up (@st.dialog)
    1. Dialog       pick one metal + view settings (units, risk band, windows), confirm
    2. Foundation   KPIs, benchmark/unit context, provenance for that metal
    3. Forecast     30-day quantile chart built from build_chart_payload()
    4. Risk         backtest metrics, calibration, quantile table, exports

Selection and settings live in st.session_state (and the ?metal= query param),
so they survive reruns and the dialog can be reopened at any time to switch.
"""
from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Metals 30-Day Forecast", page_icon="📈", layout="wide")


# --------------------------------------------------------------------------- #
# Nordlys design system: scoped CSS (theme base lives in .streamlit/config.toml)
# --------------------------------------------------------------------------- #
def inject_nordlys_css() -> None:
    try:
        from config import NORDLYS as T
    except Exception:                       # mixed-version folder: the check below explains
        return
    st.markdown(f"""<style>
@import url('{T["font_url"]}');
:root {{
  --nl-canvas:{T["canvas"]}; --nl-elevated:{T["elevated"]}; --nl-surface:{T["surface"]};
  --nl-border:{T["border"]}; --nl-text:{T["text"]}; --nl-muted:{T["muted"]};
  --nl-primary:{T["primary"]}; --nl-primary-hover:{T["primary_hover"]};
  --nl-secondary:{T["secondary"]}; --nl-secondary-border:{T["secondary_border"]}; --nl-radius:{T["radius"]};
}}
.stApp {{ background: var(--nl-canvas); color: var(--nl-text);
  font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif; }}
.stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea, .stApp button,
.stApp [data-testid="stMarkdownContainer"] {{ font-family: 'Inter', system-ui, sans-serif; }}
.stApp h1, .stApp h2, .stApp h3, .stApp h4 {{ font-family: 'Inter', system-ui, sans-serif;
  letter-spacing: -0.02em; color: var(--nl-text); }}
.stApp h1 {{ font-weight: 700; }}  .stApp h2, .stApp h3, .stApp h4 {{ font-weight: 600; }}
[data-testid="stCaptionContainer"], .stApp small {{ color: var(--nl-muted) !important; }}

/* numbers line up: prices, KPIs, tables, badges */
[data-testid="stMetricValue"], [data-testid="stMetricDelta"], [data-testid="stTable"],
[data-testid="stDataFrame"], .stApp table, .nl-num, .nl-badge, .nl-banner {{
  font-variant-numeric: tabular-nums; }}

/* chrome */
[data-testid="stHeader"] {{ background: var(--nl-elevated); border-bottom: 1px solid var(--nl-border); }}
[data-testid="stSidebar"] > div:first-child, [data-testid="stSidebarContent"] {{ background: var(--nl-elevated); }}
[data-testid="stSidebar"] {{ border-right: 1px solid var(--nl-border); }}
hr, [data-testid="stDivider"] {{ border-color: var(--nl-border) !important; }}

/* surfaces: metrics, bordered containers, expanders, dialogs, alerts */
[data-testid="stMetric"] {{ background: var(--nl-surface); border: 1px solid var(--nl-border);
  border-radius: var(--nl-radius); padding: 12px 16px; }}
[data-testid="stMetricLabel"] p {{ color: var(--nl-muted); font-size: 0.8rem; font-weight: 500; }}
[data-testid="stMetricValue"] {{ font-weight: 600; letter-spacing: -0.01em; }}
[data-testid="stVerticalBlockBorderWrapper"], .stApp [class*="st-key-nl-card"] {{
  background: var(--nl-surface); border: 1px solid var(--nl-border) !important; border-radius: var(--nl-radius); }}
[data-testid="stExpander"] details {{ background: var(--nl-surface); border: 1px solid var(--nl-border);
  border-radius: var(--nl-radius); }}
[data-testid="stExpander"] summary p {{ font-weight: 500; }}
div[role="dialog"] {{ background: var(--nl-elevated); border: 1px solid var(--nl-border); border-radius: var(--nl-radius); }}
[data-testid="stAlertContainer"] {{ border-radius: var(--nl-radius); border: 1px solid var(--nl-border); }}
[data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="base-input"] {{
  background: var(--nl-surface); border-color: var(--nl-border); border-radius: var(--nl-radius); }}

/* buttons and pills */
[data-testid="stBaseButton-primary"] {{ background: var(--nl-primary); border: 1px solid var(--nl-primary);
  color: #FFFFFF; border-radius: var(--nl-radius); font-weight: 600; }}
[data-testid="stBaseButton-primary"]:hover {{ background: var(--nl-primary-hover); border-color: var(--nl-primary-hover); color: #FFFFFF; }}
[data-testid="stBaseButton-secondary"] {{ background: var(--nl-secondary); border: 1px solid var(--nl-secondary-border);
  color: var(--nl-text); border-radius: var(--nl-radius); font-weight: 500; }}
[data-testid="stBaseButton-secondary"]:hover {{ border-color: var(--nl-muted); color: var(--nl-text); }}
[data-testid="stBaseButton-pills"] {{ background: var(--nl-secondary); border: 1px solid var(--nl-secondary-border);
  color: var(--nl-muted); border-radius: var(--nl-radius); }}
[data-testid="stBaseButton-pillsActive"] {{ background: rgba(35,134,95,0.18); border: 1px solid var(--nl-primary);
  color: var(--nl-text); border-radius: var(--nl-radius); }}

[data-testid="stButtonGroup"] button {{ border-radius: var(--nl-radius) !important; border: 1px solid var(--nl-secondary-border);
  background: var(--nl-secondary); color: var(--nl-muted); }}
[data-testid="stButtonGroup"] button[aria-checked="true"], [data-testid="stButtonGroup"] button[aria-pressed="true"] {{
  background: rgba(35,134,95,0.18); border-color: var(--nl-primary); color: var(--nl-text); }}
[data-testid="stMetric"] {{ min-height: 152px; }}
[data-testid="stSidebar"] [data-testid="stAlertContainer"] p {{ font-size: 0.8rem; line-height: 1.45; word-break: break-word; }}
[data-testid="stDialog"] div[role="dialog"] {{ background: var(--nl-elevated); }}

/* Nordlys components used in this app */
.nl-badge {{ display:inline-block; padding:2px 8px; border-radius:var(--nl-radius); font-size:0.7rem;
  font-weight:600; letter-spacing:0.04em; line-height:1.5; vertical-align:middle; border:1px solid; }}
.nl-banner {{ background: var(--nl-elevated); border:1px solid var(--nl-border); border-left:3px solid var(--nl-accent);
  border-radius: var(--nl-radius); padding:10px 14px; font-size:0.85rem; line-height:1.9; color: var(--nl-muted); }}
.nl-banner b {{ color: var(--nl-text); font-weight:600; }}
.nl-eyebrow {{ font-size:0.7rem; font-weight:600; letter-spacing:0.08em; text-transform:uppercase; color:var(--nl-muted); }}
.nl-chip {{ display:inline-flex; align-items:center; justify-content:center; min-width:34px; height:34px; padding:0 6px;
  border-radius:var(--nl-radius); font-weight:700; font-size:0.9rem; color:var(--nl-text); letter-spacing:-0.01em; }}
.nl-card-head {{ display:flex; align-items:center; gap:12px; margin-bottom:6px; }}
.nl-card-title {{ font-weight:600; font-size:1rem; color:var(--nl-text); letter-spacing:-0.02em; }}
.nl-card-sub {{ font-size:0.8rem; color:var(--nl-muted); line-height:1.45; min-height:2.9em; }}
.nl-pill {{ display:inline-block; margin-top:8px; margin-right:6px; padding:1px 8px; border-radius:var(--nl-radius);
  background:var(--nl-secondary); border:1px solid var(--nl-secondary-border); color:var(--nl-muted); font-size:0.72rem; }}
.nl-hero-sub {{ color: var(--nl-muted); font-size:0.95rem; max-width:760px; }}
.nl-title-row {{ display:flex; align-items:center; gap:12px; }}
.nl-title-row h2 {{ margin:0; padding:0; }}
.nl-title-row .nl-sub {{ color: var(--nl-muted); font-size:0.9rem; font-weight:400; }}
.js-plotly-plot .modebar {{ background: transparent !important; }}
</style>""", unsafe_allow_html=True)


inject_nordlys_css()

# --------------------------------------------------------------------------- #
# File-set check: all four .py files must come from the same release. A mixed
# folder shows a clear message instead of an ImportError/AttributeError.
# --------------------------------------------------------------------------- #
FILES_VERSION = "2026-12-02d"
_stale: list[str] = []
for _name in ("config", "data_fetcher", "forecaster"):
    try:
        _mod = __import__(_name)
        _ver = getattr(_mod, "FILES_VERSION", None)
    except Exception as _exc:  # older file that fails to import against newer ones
        _ver = f"import failed: {type(_exc).__name__}: {_exc}"
    if _ver != FILES_VERSION:
        _stale.append(f"`{_name}.py` (found: {_ver or 'older version without a version tag'})")
if _stale:
    import os as _os
    st.error(
        "**These files are from a different version than app.py:** " + ", ".join(_stale) + ".\n\n"
        f"App folder: `{_os.path.dirname(_os.path.abspath(__file__))}`\n\n"
        "Fix: stop Streamlit (Ctrl+C), unzip the **whole** latest `metals_forecast_app.zip` into a new, "
        "empty folder (or overwrite *all* files in this one), copy your `.env` across, then run "
        "`streamlit run app.py` from that folder.",
        icon=":material/error:",
    )
    st.stop()

import config
from config import METALS, DisplayMode
from data_fetcher import (
    STATUS_CACHED,
    STATUS_LIVE,
    STATUS_ANCHORS,
    STATUS_MISSING,
    STATUS_REFERENCE,
    clear_macro_cache,
    fetch_macro,
    get_sentinel_budget,
    macro_summary,
    backfill_estimate,
    clear_price_cache,
    convert_unit,
    fetch_history,
    price_source_status,
    provenance_snapshot,
)
from forecaster import (
    ENGINE_TIMESTRAL,
    ForecastBackendError,
    backtest_metal,
    build_chart_payload,
    forecast_metal,
    get_forecast_engine,
    reload_forecast_engine,
)


# Nordlys status badges: label + (background, border, text) from config.STATUS_COLORS
STATUS_STYLE = {
    STATUS_LIVE: ("LIVE", *config.STATUS_COLORS["live"]),
    STATUS_CACHED: ("CACHED", *config.STATUS_COLORS["cached"]),
    STATUS_REFERENCE: ("REFERENCE", *config.STATUS_COLORS["reference"]),
    STATUS_MISSING: ("MISSING", *config.STATUS_COLORS["missing"]),
    STATUS_ANCHORS: ("ANCHORS", *config.STATUS_COLORS["anchors"]),
}
NL = config.NORDLYS
BAND_OPTIONS: dict[str, tuple[str, str] | None] = {
    "P10–P90 (80% band)": ("p10", "p90"),
    "P25–P75 (50% band)": ("p25", "p75"),
    "No band": None,
}
DEFAULT_VIEW: dict[str, Any] = {
    "mode": DisplayMode.NATIVE,          # single metal: native units read most naturally
    "band": "P10–P90 (80% band)",
    "horizon_days": config.FORECAST_HORIZON,
    "history_points": 120,
}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def hex_to_rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def fmt_price(value: float, unit: str) -> str:
    return f"{value:,.0f} {unit}" if value >= 1000 else f"{value:,.2f} {unit}"


def pct(a: float, b: float) -> float:
    return (b / a - 1.0) * 100.0


def fmt_ts(iso_ts: str | None) -> str:
    """'2026-12-01T14:03:00+00:00' -> '2026-12-01 14:03 UTC' (tolerates odd input)."""
    if not iso_ts:
        return "n/a"
    try:
        return pd.Timestamp(iso_ts).tz_convert("UTC").strftime("%Y-%m-%d %H:%M UTC")
    except (ValueError, TypeError):
        try:
            return pd.Timestamp(iso_ts).strftime("%Y-%m-%d %H:%M UTC")
        except (ValueError, TypeError):
            return str(iso_ts)


def md(text: object) -> str:
    """Make arbitrary text safe for st.markdown/st.error (keeps Windows paths intact)."""
    s = str(text)
    for ch in ("\\", "`", "*", "_", "[", "]", "<", ">", "#", "|"):
        s = s.replace(ch, "\\" + ch)
    return s


def status_badge(status: str) -> str:
    label, bg, border, fg = STATUS_STYLE.get(status, (str(status).upper(), *config.STATUS_COLORS["reference"]))
    return f"<span class='nl-badge' style='background:{bg};border-color:{border};color:{fg}'>{label}</span>"


def status_accent(status: str) -> str:
    """Left-border accent for the provenance banner."""
    return STATUS_STYLE.get(status, ("", *config.STATUS_COLORS["reference"]))[2]


def color_dot(color: str, size: int = 10) -> str:
    return (f"<span style='display:inline-block;width:{size}px;height:{size}px;border-radius:50%;"
            f"background:{color};margin-right:6px;vertical-align:middle'></span>")


def metal_chip(spec, size: int = 34) -> str:
    """Element-symbol badge tinted with the metal's fixed color (text stays in text ink)."""
    return (f"<span class='nl-chip' style='min-width:{size}px;height:{size}px;"
            f"background:{hex_to_rgba(spec.color, 0.16)};border:1px solid {hex_to_rgba(spec.color, 0.55)}'>"
            f"{spec.chem_symbol or spec.name[:2]}</span>")


def roster() -> list[str]:
    """Project scope: Nickel, Platinum, Tin, Zinc, Lead, Rhodium, Gold."""
    return list(config.CORE_METALS)


# --------------------------------------------------------------------------- #
# Session state
# --------------------------------------------------------------------------- #
def init_state() -> None:
    ss = st.session_state
    ss.setdefault("refresh_nonce", 0)
    ss.setdefault("view_cfg", dict(DEFAULT_VIEW))
    if "active_metal" not in ss:
        # Deep link / browser reload: ?metal=gold restores the last selection
        qp = st.query_params.get("metal")
        ss.active_metal = qp if qp in METALS else None


def set_selection(metal_key: str, view_cfg: dict[str, Any]) -> None:
    st.session_state.active_metal = metal_key
    st.session_state.view_cfg = view_cfg
    st.query_params["metal"] = metal_key


def clear_selection() -> None:
    st.session_state.active_metal = None
    st.query_params.pop("metal", None)


init_state()


# --------------------------------------------------------------------------- #
# Pop-up: choose metal + view settings
# --------------------------------------------------------------------------- #
@st.dialog("Choose a metal", width="large")
def choose_metal_dialog(preselect: str | None = None) -> None:
    """Runs as its own fragment: widget changes here rerun only the dialog."""
    ss = st.session_state
    options = roster()
    current = preselect or ss.active_metal
    current = current if current in options else options[0]
    cfg = ss.view_cfg

    picked = st.pills(
        "Metal", options, default=current,
        format_func=lambda k: METALS[k].name, key="dlg_metal",
    )
    metal = picked or current          # clicking the active pill again deselects it
    spec = METALS[metal]

    # Preview: pulls only the highlighted metal. A metal never downloaded before is
    # NOT backfilled just for browsing (protects the Metal Sentinel free-tier quota).
    lookback = ss.get("lookback_days", config.HISTORY_LOOKBACK_DAYS)
    pending = backfill_estimate(metal, lookback)
    if pending:
        with st.container(border=True):
            st.markdown(
                f"<div class='nl-card-head'>{metal_chip(spec)}<div class='nl-card-title'>{spec.name}</div></div>"
                f"<div class='nl-card-sub'>{spec.benchmark} · {spec.venue} · quoted in {spec.native_unit}</div>",
                unsafe_allow_html=True,
            )
            st.caption(f"Not downloaded yet. Confirming pulls ~{lookback} days of history from "
                       f"Metal Sentinel once (about {pending} requests); later refreshes fetch only new days.")
        hist = None
    else:
        with st.spinner(f"Loading {spec.name}…"):
            hist = fetch_history(metal, lookback, ss.refresh_nonce)
    if hist is not None:
        render_preview(spec, hist)

    st.markdown("**View settings**")
    c1, c2 = st.columns(2)
    mode = c1.radio("Display units", DisplayMode.ALL, index=DisplayMode.ALL.index(cfg["mode"]))
    band = c2.radio("Risk band", list(BAND_OPTIONS), index=list(BAND_OPTIONS).index(cfg["band"]))
    c3, c4 = st.columns(2)
    horizon_days = c3.slider("Forecast days shown", 5, config.FORECAST_HORIZON, int(cfg["horizon_days"]))
    history_points = c4.slider("History shown (business days)", 20, 250, int(cfg["history_points"]), step=10)

    st.divider()
    b1, b2, _ = st.columns([1, 1, 2])
    if b1.button("Confirm", type="primary", width="stretch"):
        set_selection(metal, {"mode": mode, "band": band,
                              "horizon_days": horizon_days, "history_points": history_points})
        st.rerun()                     # closes the dialog, full rerun with new focus
    if b2.button("Cancel", width="stretch"):
        st.rerun()                     # closes without touching saved state


def render_preview(spec, hist: dict) -> None:
    last = float(hist["series"].iloc[-1])
    with st.container(border=True):
        st.markdown(
            f"<div class='nl-card-head'>{metal_chip(spec)}<div class='nl-card-title'>{spec.name}</div>"
            f"{status_badge(hist['status'])}</div>"
            f"<div class='nl-card-sub'>{spec.benchmark} · {spec.venue} · quoted in {spec.native_unit}</div>",
            unsafe_allow_html=True,
        )
        c1, c2 = st.columns(2)
        c1.metric(f"Last ({hist['last_obs_date']})", fmt_price(last, spec.native_unit))
        c2.metric("Equivalent", fmt_price(convert_unit(last, spec.native_unit, config.Unit.USD_KG),
                                          config.Unit.USD_KG))
        if hist["status"] != STATUS_LIVE:
            st.caption(f"{hist['source']}. {hist['message']}")


# --------------------------------------------------------------------------- #
# Sidebar (global data settings)
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("Data & model")
    if st.button("Refresh Live Data", width="stretch",
                 help="Clears cached prices and re-pulls from the API."):
        clear_price_cache()
        clear_macro_cache()
        st.session_state.refresh_nonce += 1
        st.toast("Price and macro caches cleared. Pulling fresh data…")

    st.select_slider("History requested (calendar days)", options=[365, 545, 730, 1095],
                     value=config.HISTORY_LOOKBACK_DAYS, key="lookback_days")

    # Cross-metal covariates need every metal stored once. Offer a one-time download.
    _pending = {k: backfill_estimate(k, st.session_state.lookback_days) for k in roster()}
    _pending = {k: v for k, v in _pending.items() if v}
    if _pending:
        st.caption(f"{len(_pending)} metal(s) not downloaded yet, so forecasts use fewer peer-metal inputs.")
        if st.button(f"Download all metals (~{sum(_pending.values())} requests, one time)",
                     width="stretch", key="download_all"):
            import time as _time
            _bar = st.progress(0.0, text="Starting…")
            _budget = get_sentinel_budget()
            for _i, _k in enumerate(_pending, start=1):
                # Explicit user request: wait for the per-minute window instead of pausing history.
                _need = min(_pending[_k], config.SENTINEL_MAX_PER_MINUTE)
                _t0 = _time.monotonic()
                while _budget.headroom() < _need and _time.monotonic() - _t0 < 65:
                    _bar.progress((_i - 1) / len(_pending),
                                  text=f"Waiting for the per-minute rate limit before {METALS[_k].name}…")
                    _time.sleep(2)
                _bar.progress(_i / len(_pending), text=f"Downloading {METALS[_k].name}…")
                _r = fetch_history(_k, st.session_state.lookback_days, st.session_state.refresh_nonce)
                if _r["status"] != STATUS_LIVE:
                    st.caption(f"{METALS[_k].name}: {_r['status'].upper()} · {_r['message'][:140]}")
            st.toast("Download finished; paused histories continue on the next refresh.")
            st.rerun()

    try:
        engine = get_forecast_engine()
    except Exception as exc:
        st.error(f"Forecast engine failed to start ({type(exc).__name__}: {exc}). If you recently "
                 "replaced files, make sure app.py, config.py, data_fetcher.py and forecaster.py all "
                 "come from the same zip, then stop and restart `streamlit run app.py`.", icon=":material/error:")
        st.stop()
    st.caption(f"Horizon: {config.FORECAST_HORIZON} business days · Quantiles: "
               + ", ".join(config.quantile_label(q).upper() for q in config.QUANTILES))


nonce = st.session_state.refresh_nonce
lookback_days = st.session_state.lookback_days
# Macro covariates (FRED): fetched before any forecast so the model can use them.
macro = fetch_macro(lookback_days, nonce)


# --------------------------------------------------------------------------- #
# Landing: no metal chosen yet
# --------------------------------------------------------------------------- #
def render_landing() -> None:
    st.markdown("<div class='nl-eyebrow'>Commodity forecasting</div>", unsafe_allow_html=True)
    st.title("Metals 30-Day Probabilistic Forecast")
    st.markdown("<div class='nl-hero-sub'>Zero-shot quantile forecasts (P10 floor · P50 expected · P90 ceiling) "
                "from Timestral-28M, conditioned on the other metals, FRED macro series and the calendar. "
                "Pick a metal to see its outlook, risk band and calibration.</div>", unsafe_allow_html=True)
    st.write("")
    if st.button("Choose Metal", type="primary", key="landing_choose"):
        choose_metal_dialog()

    st.write("")
    st.markdown("<div class='nl-eyebrow'>Roster · 7 metals</div>", unsafe_allow_html=True)
    keys = roster()
    cols = st.columns(4)
    for i, key in enumerate(keys):
        spec = METALS[key]
        with cols[i % 4]:
            with st.container(border=True, key=f"nl-card-{key}"):
                st.markdown(
                    f"<div class='nl-card-head'>{metal_chip(spec)}"
                    f"<div class='nl-card-title'>{spec.name}</div></div>"
                    f"<div class='nl-card-sub'>{spec.benchmark}</div>"
                    f"<span class='nl-pill'>{spec.native_unit}</span><span class='nl-pill'>{spec.venue}</span>",
                    unsafe_allow_html=True)
                if st.button("Select", key=f"landing_pick_{key}", width="stretch"):
                    choose_metal_dialog(preselect=key)


# --------------------------------------------------------------------------- #
# Chart builders (consume the build_chart_payload() structure only)
# --------------------------------------------------------------------------- #
def _tick_format(payload: dict) -> str:
    """Pick axis precision from the displayed magnitude (e.g. zinc is ~3 USD/kg)."""
    last_vals = [s["history"][-1]["value"] for s in payload["series"] if s["axis"] == "left" and s["history"]]
    smallest = min(last_vals) if last_vals else 1000
    return ",.2f" if smallest < 50 else ",.1f" if smallest < 1000 else ",.0f"


# Nordlys chart roles (fixed, independent of the metal). Contrast on #0A0E17:
# actual 13.1:1, P50 5.9:1, band edge 7.7:1; gridlines deliberately recessive.
CHART = {
    "actual": "#C9D6EA",                     # crisp ice for realised prices
    "p50": NL["primary_hover"],              # emerald #2EA073 for the median path
    "band_fill": "rgba(35,134,95,0.20)",     # translucent emerald #23865F
    "band_edge": "rgba(63,184,132,0.45)",    # hairline edge of the P10–P90 band
    "marker": NL["muted"],                   # forecast-start rule and label
}
FONT_FAMILY = "Inter, system-ui, -apple-system, 'Segoe UI', sans-serif"


def nordlys_layout(fig: go.Figure, height: int) -> go.Figure:
    """Nordlys chart chrome: sits on the #0A0E17 canvas, Inter everywhere, recessive grid."""
    font = dict(family=FONT_FAMILY, color=NL["text"], size=12)
    fig.update_layout(
        # plot area = canvas colour (not transparent): Plotly outlines hover spikes in this colour
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=NL["canvas"], font=font,
        hoverlabel=dict(bgcolor=NL["surface"], bordercolor=NL["border"],
                        font=dict(family=FONT_FAMILY, color=NL["text"], size=12)),
        legend=dict(bgcolor="rgba(0,0,0,0)", borderwidth=0,
                    font=dict(family=FONT_FAMILY, color=NL["muted"], size=12)),
    )
    axis = dict(gridcolor=NL["grid"], gridwidth=1, zeroline=False, linecolor=NL["border"], showline=True,
                ticks="outside", ticklen=4, tickcolor=NL["border"],
                tickfont=dict(family=FONT_FAMILY, color=NL["muted"], size=11),
                title_font=dict(family=FONT_FAMILY, color=NL["muted"], size=12), title_standoff=12)
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def build_figure(payload: dict) -> go.Figure:
    fig = go.Figure()
    band = payload["band"]
    single = len(payload["series"]) == 1          # single-metal view: Nordlys roles, not metal hue
    for s in payload["series"]:
        yaxis = "y2" if s["axis"] == "right" else "y"
        unit = s["unit"]
        c_actual = CHART["actual"] if single else s["color"]
        c_p50 = CHART["p50"] if single else s["color"]
        c_fill = CHART["band_fill"] if single else hex_to_rgba(s["color"], 0.18)
        c_edge = CHART["band_edge"] if single else hex_to_rgba(s["color"], 0.4)
        group = None if single else s["id"]           # grouping stacks legend items vertically
        hx = [p["date"] for p in s["history"]]
        hy = [p["value"] for p in s["history"]]
        fx = [p["date"] for p in s["forecast"]]

        fig.add_trace(go.Scatter(
            x=hx, y=hy, mode="lines", name="Actual" if single else f"{s['label']} actual",
            legendgroup=group, yaxis=yaxis, line=dict(color=c_actual, width=1.8),
            hovertemplate=f"Actual %{{y:,.2f}} {unit}<extra></extra>",
        ))
        if band:
            lo, hi = band["lower"], band["upper"]
            fig.add_trace(go.Scatter(
                x=fx, y=[p[hi] for p in s["forecast"]], mode="lines", line=dict(width=1, color=c_edge),
                legendgroup=group, showlegend=False, hoverinfo="skip", yaxis=yaxis,
            ))
            fig.add_trace(go.Scatter(
                x=fx, y=[p[lo] for p in s["forecast"]], mode="lines", line=dict(width=1, color=c_edge),
                fill="tonexty", fillcolor=c_fill,
                name=f"{lo.upper()}–{hi.upper()} band", legendgroup=group, hoverinfo="skip", yaxis=yaxis,
            ))
        custom = np.array([[p["p10"], p["p90"]] for p in s["forecast"]])
        fig.add_trace(go.Scatter(
            x=[hx[-1]] + fx, y=[hy[-1]] + [p["p50"] for p in s["forecast"]],
            customdata=np.vstack([[hy[-1], hy[-1]], custom]),
            mode="lines", name="P50 forecast", legendgroup=group, yaxis=yaxis,
            line=dict(color=c_p50, width=2.4, dash="dash"),
            hovertemplate=(f"P50 %{{y:,.2f}} {unit}<br>P10 %{{customdata[0]:,.2f}} · "
                           f"P90 %{{customdata[1]:,.2f}}<extra></extra>"),
        ))

    if payload["forecastStart"]:
        fig.add_vline(x=payload["forecastStart"], line_width=1, line_dash="dash", line_color=CHART["marker"])
        fig.add_annotation(x=payload["forecastStart"], y=1.0, yref="paper", yanchor="bottom",
                           xanchor="left", xshift=6, text="forecast start", showarrow=False,
                           font=dict(family=FONT_FAMILY, size=11, color=CHART["marker"]))

    fig.update_layout(
        hovermode="x unified", margin=dict(l=8, r=8, t=56, b=8),
        legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="left", x=0,
                    traceorder="normal", itemwidth=40, entrywidth=0),
        yaxis=dict(title=payload["axes"]["left"], tickformat=_tick_format(payload)),
    )
    if payload["axes"].get("right"):
        fig.update_layout(yaxis2=dict(title=payload["axes"]["right"], overlaying="y", side="right",
                                      showgrid=False, tickformat=",.0f"))
    fig = nordlys_layout(fig, 480)
    fig.update_xaxes(showspikes=True, spikemode="across", spikesnap="cursor", spikecolor=NL["muted"],
                     spikethickness=1, spikedash="dot")
    return fig


def calibration_figure(bt: dict, color: str) -> go.Figure:
    cal = bt["calibration"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 100], y=[0, 100], mode="lines", name="Perfect calibration",
                             line=dict(color=NL["muted"], dash="dot", width=1)))
    fig.add_trace(go.Scatter(
        x=[c["nominal"] for c in cal], y=[c["observed"] for c in cal], mode="lines+markers+text",
        text=[c["label"] for c in cal], textposition="top left", name="Observed",
        textfont=dict(family=FONT_FAMILY, color=NL["muted"], size=11),
        line=dict(color=CHART["p50"], width=2), marker=dict(size=8, color=CHART["p50"],
                                                             line=dict(color=NL["canvas"], width=2)),
        hovertemplate="%{text}: nominal %{x:.0f}% · observed %{y:.1f}%<extra></extra>",
    ))
    fig.update_layout(margin=dict(l=10, r=10, t=10, b=10),
                      xaxis=dict(title="Nominal quantile (%)", range=[-2, 102]),
                      yaxis=dict(title="Realized ≤ quantile (%)", range=[-2, 116], tickvals=[0, 20, 40, 60, 80, 100]),
                      legend=dict(orientation="h", y=-0.25))
    return nordlys_layout(fig, 320)



# --------------------------------------------------------------------------- #
# Status blocks
# --------------------------------------------------------------------------- #
def render_data_status(hist: dict, engine_name: str | None = None) -> None:
    """Price-data provenance with the exact reason for anything other than LIVE."""
    engine_part = f" &nbsp;·&nbsp; engine <b>{engine_name}</b>" if engine_name else ""
    st.markdown(
        f"<div class='nl-banner' style='--nl-accent:{status_accent(hist['status'])}'>"
        f"<span class='nl-eyebrow'>Price data</span> &nbsp;{status_badge(hist['status'])} &nbsp;"
        f"<b>{hist['source']}</b>"
        f"{' &nbsp;·&nbsp; symbol <b>' + hist['symbol'] + '</b>' if hist.get('symbol') else ''}"
        f" &nbsp;·&nbsp; as of <b>{fmt_ts(hist.get('as_of'))}</b>"
        f" &nbsp;·&nbsp; last observation <b>{hist['last_obs_date']}</b>{engine_part}</div>",
        unsafe_allow_html=True,
    )
    if hist["status"] == STATUS_CACHED:
        st.warning(f"Using the stored copy of the last good pull. Why live failed: {md(hist['message'])}", icon=":material/warning:")
    elif hist["status"] == STATUS_ANCHORS:
        share = hist.get("interpolated_share")
        st.warning("**Backup data: interpolated between a few real prices.** "
                   + (f"About {share:.0%} of the days shown are interpolated, not market prices. " if share is not None else "")
                   + "Forecasts from this series are much less reliable than from daily history. "
                   f"Details: {md(hist['message'])}", icon=":material/warning:")
    elif hist["status"] == STATUS_REFERENCE:
        st.error("**Synthetic REFERENCE data, not market prices.** Do not use these figures for decisions. "
                 f"Why: {md(hist['message'])}", icon=":material/error:")


def render_model_inputs(fc: dict, macro: dict) -> None:
    """Exactly which covariates conditioned this forecast."""
    cond = fc.get("conditioning")
    with st.expander("Model inputs used for this forecast", expanded=False):
        if not cond:
            st.caption("No covariates: the forecast came from the fallback baseline, not Timestral-28M.")
            return
        rows = []
        for k in cond.get("peer_metals", []):
            rows.append({"Group": "Peer metal (past)", "Input": METALS[k].name,
                         "Source": "stored Metal Sentinel / Metals-API prices", "Status": "used"})
        used_macro = set(cond.get("macro", []))
        for key, m in macro.items():
            rows.append({"Group": "Macro (past)", "Input": f"{m['name']} ({m['fred_id']})",
                         "Source": m["source"], "Status": ("used" if key in used_macro else "not used")
                         + f" · {m['status'].upper()}" + (f" · last {m['last_obs_date']}" if m["last_obs_date"] else ""),
                         "Why it matters": m["why"]})
        for n in cond.get("known_covariates", []) + cond.get("categorical_known_covariates", []):
            rows.append({"Group": "Calendar (past + 30-day future)", "Input": n, "Source": "computed",
                         "Status": "used"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        missing = [m for m in macro.values() if m["status"] == STATUS_MISSING]
        for m in missing:
            st.caption(f"{m['name']} ({m['fred_id']}): {m['message']}")


# --------------------------------------------------------------------------- #
# Focused view for the selected metal
# --------------------------------------------------------------------------- #
def render_metal_view(key: str, cfg: dict[str, Any]) -> None:
    spec = METALS[key]

    # Data + inference for this metal only (all cached)
    with st.spinner(f"Loading {spec.name} and running the forecast…"):
        hist = fetch_history(key, lookback_days, nonce)
        s = hist["series"]
        ctx = tuple(np.round(s.values[-config.CONTEXT_LENGTH:], 6).tolist())
        try:
            fc = forecast_metal(key, ctx, s.index[-1].date().isoformat(), refresh_nonce=nonce)
            bt = backtest_metal(key, tuple(np.round(s.values, 6).tolist()), refresh_nonce=nonce,
                                last_date=s.index[-1].date().isoformat())
        except ForecastBackendError as exc:   # strict mode: no baseline, show why instead
            st.markdown(f"<div class='nl-title-row'>{metal_chip(spec, 38)}<h2>{spec.name}</h2></div>",
                        unsafe_allow_html=True)
            render_data_status(hist)
            st.error(f"**No forecast shown: Timestral-28M did not run.** {md(exc)}\n\n"
                     "The random-walk baseline is disabled (TIMESTRAL_ALLOW_FALLBACK=false). Fix the "
                     "cause above (run `python check_timestral.py` for details), then press "
                     "**Retry loading model** in the sidebar.", icon=":material/error:")
            if st.button("Change metal", type="secondary", key="header_choose_err"):
                choose_metal_dialog()
            return
    histories, forecasts = {key: hist}, {key: fc}
    h_idx = int(cfg["horizon_days"]) - 1

    # ---- Header: active metal + switch button -------------------------------
    head, btn = st.columns([5, 1], vertical_alignment="center")
    head.markdown(
        f"<div class='nl-title-row'>{metal_chip(spec, 38)}<h2>{spec.name}</h2>"
        f"<span class='nl-sub'>30-day outlook · {spec.benchmark}</span></div>",
        unsafe_allow_html=True,
    )
    if btn.button("Change metal", type="secondary", width="stretch", key="header_choose"):
        choose_metal_dialog()
    st.caption(f"View: {cfg['mode']} · {cfg['band']} · {cfg['horizon_days']} forecast days · "
               f"{cfg['history_points']} days of history")

    # ---- Foundation: provenance ---------------------------------------------
    render_data_status(hist, fc["engine"])
    diag = fc.get("diagnostics") or {}
    if fc["engine"] != ENGINE_TIMESTRAL:
        st.warning(md(fc["engine_note"]), icon=":material/warning:")
    elif fc.get("engine_note"):
        st.caption(fc["engine_note"])
    if (diag.get("output") or {}).get("flat_p50"):
        st.info("The P50 path is essentially flat. Likely reasons: "
                + "; ".join(diag.get("flatness_reasons") or ["none detected"]) + ".", icon=":material/info:")
    render_model_inputs(fc, macro)
    with st.expander("Model diagnostics (inputs, shapes, engine status)"):
        st.json(diag, expanded=False)

    # ---- Foundation: KPI cards ----------------------------------------------
    st.subheader("Foundation")
    start = fc["start_value"]
    q = {lbl: fc["quantiles"][lbl][h_idx] for lbl in ("p10", "p50", "p90")}
    unit = spec.native_unit
    num = (lambda v: f"{v:,.0f}") if start >= 1000 else (lambda v: f"{v:,.2f}")
    st.caption(f"Prices in {unit} · forecast day D{cfg['horizon_days']} · start {fc['start_date']}")
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Last price", num(start), help=f"{unit}, {spec.benchmark}", border=True)
    k2.metric("P50 expected", num(q["p50"]),
              delta=f"{pct(start, q['p50']):+.1f}%", border=True)
    k3.metric("P10 floor", num(q["p10"]), delta=f"{pct(start, q['p10']):+.1f}%", border=True)
    k4.metric("P90 ceiling", num(q["p90"]), delta=f"{pct(start, q['p90']):+.1f}%", border=True)
    k5.metric("P10–P90 width", f"{(q['p90'] - q['p10']) / start * 100:.1f}%",
              help="Spread of the 80% band as % of the start price. Wider = more uncertainty.", border=True)

    with st.expander("Benchmark & unit context"):
        usd_kg = convert_unit(start, unit, config.Unit.USD_KG)
        st.dataframe(pd.DataFrame([
            {"Field": "Benchmark", "Value": spec.benchmark},
            {"Field": "Venue", "Value": spec.venue},
            {"Field": "Native quote unit", "Value": unit},
            {"Field": "Last price (USD/kg)", "Value": f"{usd_kg:,.4f}"},
            {"Field": "Metal Sentinel symbol", "Value": spec.sentinel_symbol or "not covered"},
            {"Field": "Active price source", "Value": f"{hist['source']} ({hist.get('symbol') or 'n/a'})"},
            {"Field": "Chart color", "Value": spec.color},
        ]), hide_index=True, width="stretch")
        st.caption("1 troy oz = 0.0311035 kg · 1 lb = 0.453592 kg · 1 MT = 1,000 kg. "
                   "Base metals quoted per lb by the API are converted to USD/MT.")

    # ---- Forecast chart (from the Bklit-compatible payload) ------------------
    st.subheader("30-day forecast")
    payload = build_chart_payload(
        histories, forecasts, [key], cfg["mode"],
        int(cfg["history_points"]), int(cfg["horizon_days"]), BAND_OPTIONS[cfg["band"]],
    )
    st.plotly_chart(build_figure(payload), width="stretch", key=f"chart_{key}")

    with st.expander("Structured chart data (JSON props for Bklit UI / React)"):
        st.download_button("Download chart payload (.json)", json.dumps(payload, indent=2),
                           file_name=f"{key}_chart_payload.json", mime="application/json")
        st.json(payload, expanded=False)

    # ---- Risk calibration ----------------------------------------------------
    st.subheader("Risk & calibration")
    left, right = st.columns([2, 3])
    with left:
        if bt.get("available"):
            st.metric("MAPE (P50)", f"{bt['mape']:.1f}%", border=True)
            hit = bt["directional_hit_rate"]
            st.metric("Directional hit rate", f"{hit:.0f}%" if hit is not None else "n/a", border=True,
                      help="Share of forecast days where P50 called the up/down move correctly. "
                           "n/a when the P50 path is flat (e.g. the zero-drift baseline).")
            st.metric(f"{bt['band']} coverage", f"{bt['coverage']:.0f}%",
                      delta=f"{bt['coverage'] - bt['nominal_coverage']:+.0f} pts vs {bt['nominal_coverage']:.0f}% target",
                      delta_color="off", border=True)
            st.caption(f"Rolling-origin backtest: {bt['n_windows']} windows × {config.FORECAST_HORIZON} "
                       f"days ({bt['n_points']} points) · engine {', '.join(bt['engines'])}")
        else:
            st.info(bt.get("reason", "Backtest unavailable"))
    with right:
        if bt.get("available"):
            st.plotly_chart(calibration_figure(bt, spec.color), width="stretch", key=f"cal_{key}")

    table = pd.DataFrame(fc["quantiles"], index=pd.Index(fc["dates"], name="date"))
    table.columns = [c.upper() for c in table.columns]
    table["P50 Δ%"] = (table["P50"] / start - 1) * 100
    table["P10–P90 width %"] = (table["P90"] - table["P10"]) / start * 100
    with st.expander("Forecast quantile table"):
        st.dataframe(table.style.format("{:,.2f}"), width="stretch")
        d1, d2 = st.columns(2)
        d1.download_button(f"Download {spec.name} forecast (.csv)", table.to_csv(),
                           file_name=f"{key}_forecast_{fc['start_date']}.csv", mime="text/csv")
        d2.download_button(
            "Download provenance (.json)",
            json.dumps({"provenance": provenance_snapshot(histories), "forecast": fc,
                        "backtest": bt, "view": cfg}, indent=2, default=str),
            file_name=f"{key}_provenance.json", mime="application/json",
        )


# --------------------------------------------------------------------------- #
# Router
# --------------------------------------------------------------------------- #
with st.sidebar:
    if st.session_state.active_metal:
        st.divider()
        if st.button("Choose another metal", width="stretch", key="sidebar_choose"):
            choose_metal_dialog()
        if st.button("Back to roster", width="stretch", key="sidebar_reset"):
            clear_selection()
            st.rerun()

if st.session_state.active_metal:
    render_metal_view(st.session_state.active_metal, st.session_state.view_cfg)
else:
    render_landing()

def render_engine_status_sidebar(engine) -> None:
    """Drawn last so it reflects inference errors raised while rendering this run."""
    with st.sidebar:
        st.divider()
        st.caption("Forecast engine")
        client = engine.client
        if not hasattr(client, "status"):            # an older forecaster.py is on disk / in memory
            st.error("forecaster.py is out of date for this app.py. Replace it with the latest file, "
                     "then stop and restart `streamlit run app.py`.", icon=":material/error:")
        elif client.available:
            st.success(f"{client.model_id} running locally on {client.device}", icon=":material/check_circle:")
            if client.last_inference_error:
                st.warning(f"Last inference error: {client.last_inference_error}", icon=":material/warning:")
            else:
                st.caption("Conditioned on stored peer-metal prices + calendar covariates.")
        else:
            consequence = ("the random-walk baseline is used (flat P50)"
                           if getattr(engine, "allow_fallback", True)
                           else "no forecasts are shown (fallback disabled)")
            st.warning(f"Timestral-28M not loaded, so {consequence}. "
                       f"Stage: {client.error_stage}. {md(client.error)}", icon=":material/warning:")
            if client.error_traceback:
                with st.expander("Full error"):
                    st.code(client.error_traceback, language="text")
            if st.button("Retry loading model", width="stretch", key="retry_model"):
                engine = reload_forecast_engine()
                st.rerun()


def render_price_source_sidebar() -> None:
    """Drawn last so the request counter includes calls made while rendering this run."""
    with st.sidebar:
        st.divider()
        st.caption("Price source")
        src = price_source_status()
        if src["sentinel_configured"]:
            b = src["sentinel_budget"]
            st.success(f"Metal Sentinel key loaded from {src['sentinel_key_source']}", icon=":material/check_circle:")
            st.progress(min(b["used"] / b["limit"], 1.0),
                        text=f"Requests today: {b['used']} / {b['limit']} (UTC {b['day']})")
        else:
            st.error(f"Metal Sentinel key not usable: {md(src['sentinel_problem'].rstrip('.'))}. "
                     "Metals show CACHED or REFERENCE data until this is fixed.", icon=":material/error:")
        if not src["metals_api_configured"]:
            st.caption("Tin isn't covered by Metal Sentinel. Set METALS_API_KEY for a live tin source.")

        st.divider()
        st.caption("Macro covariates (FRED)")
        counts = macro_summary(macro)
        n = len(macro)
        line = f"{counts.get(STATUS_LIVE, 0)} live · {counts.get(STATUS_CACHED, 0)} stored · {counts.get(STATUS_MISSING, 0)} missing of {n}"
        (st.success if counts.get(STATUS_MISSING, 0) == 0 else st.warning)(line, icon=":material/monitoring:")
        with st.expander("Macro series detail"):
            for m in macro.values():
                st.markdown(f"{status_badge(m['status'])} **{m['name']}** ({m['fred_id']})"
                            + (f" · last {m['last_obs_date']}" if m["last_obs_date"] else ""),
                            unsafe_allow_html=True)
                if m["status"] != STATUS_LIVE:
                    st.caption(m["message"])


render_engine_status_sidebar(engine)
render_price_source_sidebar()

st.caption("Forecasts are probabilistic model outputs, not investment advice. "
           "Quantile bands describe model uncertainty and can under-state tail risk.")
