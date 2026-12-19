"""Shared utilities, data loaders, theme, and HTML-safe UI helpers for the DE-LU cockpit."""

from __future__ import annotations

import html
import json
import math
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pyarrow as pa  # noqa: F401 - explicit web runtime pin
import streamlit as st

# ---------------------------------------------------------------------------
# Paths (relative to repository root; zero hardcoded user home paths)
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data" / "processed"

# ---------------------------------------------------------------------------
# Verbatim disclosure & footer strings
# ---------------------------------------------------------------------------
HONESTY_BANNER_TEXT = (
    "Scope Notice: Pure Day-Ahead (DA) spot arbitrage simulation on ENTSO-E DE-LU prices "
    "(1 MW / 2 MWh standalone BESS, zero look-ahead, frozen 2024 OOS calibration). "
    "Excludes intraday re-trading (IDC/IDA), FCR/aFRR/mFRR balancing reserves, network fees, "
    "and order-book slippage — therefore NOT directly comparable to gross commercial multi-market revenue stacks."
)

VERBATIM_FOOTER_TEXT = (
    "Data: ENTSO-E Transparency Platform (DE-LU). Built with Pyomo, HiGHS, MLForecast & Plotly. MIT License"
)

# ---------------------------------------------------------------------------
# Okabe-Ito colorblind-safe palette & institutional neutral theme
# ---------------------------------------------------------------------------
NAVY = "#0F4C81"
BLUE = "#0072B2"
SKY = "#56B4E9"
TEAL = "#009E73"
ORANGE = "#E69F00"
AMBER_TEXT = "#9A5B00"  # Accessible dark amber for text/badges on light or white text
VERMILION = "#D55E00"
PURPLE = "#CC79A7"
SLATE = "#4B5563"
TEXT_DARK = "#1F2937"
TEXT_MUTED = "#4B5563"
BG_WHITE = "#FFFFFF"
BG_SURFACE = "#F6F8FA"
BORDER_LIGHT = "#D1D5DB"

OKABE_ITO_SEQUENCE = [NAVY, ORANGE, SKY, TEAL, VERMILION, PURPLE, BLUE, SLATE]

_ALLOWED_CARD_COLORS = frozenset(
    {
        NAVY,
        BLUE,
        SKY,
        TEAL,
        ORANGE,
        AMBER_TEXT,
        VERMILION,
        PURPLE,
        SLATE,
        TEXT_DARK,
        TEXT_MUTED,
        "#6B7280",
        "#B45309",
    }
)

_ALLOWED_ALIGNMENTS = frozenset({"left", "right", "center"})

STRATEGY_LABELS: dict[str, str] = {
    "perfect_foresight": "Perfect Foresight",
    "ens_ewa": "ens_ewa (Online EWA)",
    "stochastic_ewa": "stochastic_ewa (CVaR80)",
    "ens_equal": "ens_equal",
    "lgbm": "lgbm (Split)",
    "lear_vanilla": "lear_vanilla (Merged)",
    "lear_long": "lear_long (721d Split)",
    "lear_short": "lear_short (84d Split)",
    "naive": "naive (D-1/D-7)",
    "rule_quantile": "rule_quantile",
    "d1_persistence": "D-1 Persistence",
}

STRATEGY_COLORS: dict[str, str] = {
    "perfect_foresight": SLATE,
    "ens_ewa": NAVY,
    "stochastic_ewa": PURPLE,
    "ens_equal": SKY,
    "lgbm": ORANGE,
    "lear_vanilla": TEAL,
    "lear_long": BLUE,
    "lear_short": "#7A6A9B",
    "naive": "#9CA3AF",
    "rule_quantile": VERMILION,
    "d1_persistence": ORANGE,
}

WEATHER_REGIME_COLORS: dict[str, str] = {
    "Winter Dunkelflaute Spike": VERMILION,
    "PV Deep Negative": BLUE,
    "Normal Low-Vol": SLATE,
}

VERDICT_STYLES: dict[str, tuple[str, str, str]] = {
    "PASS": ("#E6F6F1", "#00664B", "#009E73"),
    "MIXED": ("#FEF3C7", "#92400E", "#D97706"),
    "FAIL": ("#FDEEE6", "#9A3412", "#D55E00"),
}

MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


# ---------------------------------------------------------------------------
# Security & HTML/Plotly escaping helpers
# ---------------------------------------------------------------------------
def safe_text(value: object) -> str:
    """HTML-escape any dynamic value before inserting into HTML markup."""
    return html.escape(str(value), quote=True)


def escape_plotly_text(value: object) -> str:
    """Escape dynamic JSON/Parquet strings interpolated into Plotly titles/annotations/hover."""
    return html.escape(str(value), quote=True)


def safe_color(color: str, fallback: str = NAVY) -> str:
    """Allowlist CSS accent colors."""
    return color if color in _ALLOWED_CARD_COLORS else fallback


def safe_https_url(url: object) -> str:
    """Allow only https:// external URLs."""
    text = str(url).strip()
    if text.startswith("https://"):
        return html.escape(text, quote=True)
    return "#"


def contrast_text_color(hex_bg: str) -> str:
    """Return high-contrast WCAG text color (#FFFFFF or #1F2937) for a hex background."""
    if not _is_valid_hex_color(hex_bg):
        return TEXT_DARK
    cleaned = hex_bg[1:]
    r_s = int(cleaned[0:2], 16) / 255.0
    g_s = int(cleaned[2:4], 16) / 255.0
    b_s = int(cleaned[4:6], 16) / 255.0

    def _lin(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    lum = 0.2126 * _lin(r_s) + 0.7152 * _lin(g_s) + 0.0722 * _lin(b_s)
    contrast_white = 1.05 / (lum + 0.05)
    contrast_dark = (lum + 0.05) / (0.019 + 0.05)  # #1F2937 relative luminance ~ 0.019
    return "#FFFFFF" if contrast_white >= contrast_dark else TEXT_DARK


def lerp_hex_color(hex_a: str, hex_b: str, t: float) -> str:
    """Linearly interpolate between two 6-digit hex colors with t clipped to [0, 1]."""
    tt = float(np.clip(t, 0.0, 1.0))
    a = hex_a.lstrip("#")
    b = hex_b.lstrip("#")
    r = round(int(a[0:2], 16) + (int(b[0:2], 16) - int(a[0:2], 16)) * tt)
    g = round(int(a[2:4], 16) + (int(b[2:4], 16) - int(a[2:4], 16)) * tt)
    bl = round(int(a[4:6], 16) + (int(b[4:6], 16) - int(a[4:6], 16)) * tt)
    return f"#{r:02X}{g:02X}{bl:02X}"


def validate_session_choice(key: str, valid_values: list[Any], default: Any) -> Any:
    """Ensure st.session_state[key] belongs to valid_values before widget construction."""
    if key not in st.session_state:
        st.session_state[key] = default
        return default
    cur = st.session_state[key]
    if isinstance(cur, bool) and not isinstance(default, bool):
        st.session_state[key] = default
        return default
    if isinstance(default, float):
        is_num = isinstance(cur, (int, float)) and not isinstance(cur, bool)
        matched = [v for v in valid_values if math.isclose(float(cur), float(v), abs_tol=1e-9)] if is_num else []
        if matched:
            st.session_state[key] = matched[0]
            return matched[0]
        st.session_state[key] = default
        return default
    if cur not in valid_values:
        st.session_state[key] = default
        return default
    return cur


def validate_session_date(key: str, min_date: date, max_date: date, default: date) -> date:
    """Ensure st.session_state[key] is a valid date within [min_date, max_date]."""
    if key not in st.session_state:
        st.session_state[key] = default
        return default
    cur = st.session_state[key]
    if isinstance(cur, str):
        try:
            cur = date.fromisoformat(cur)
        except ValueError:
            cur = default
    if type(cur) is not date or cur < min_date or cur > max_date:
        cur = default
    st.session_state[key] = cur
    return cur


# ---------------------------------------------------------------------------
# Cached read-only loaders (data/processed/)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_kpis_summary() -> dict[str, Any]:
    return json.loads((DATA_DIR / "kpis_summary.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_trader_postmortems() -> dict[str, Any]:
    return json.loads((DATA_DIR / "trader_postmortems_de.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_parquet(filename: str) -> pd.DataFrame:
    allowed = {
        "annual_performance_de.parquet",
        "cycling_frontier_de.parquet",
        "daily_dispatch_2025_de.parquet",
        "de_2024_vs_2025.parquet",
        "dm_matrix_de.parquet",
        "ewa_weights_de.parquet",
        "failure_matrix_de.parquet",
        "forecasts_de.parquet",
        "hourly_dispatch_2025_de.parquet",
        "hypotheses_verdicts.parquet",
        "panel_de.parquet",
        "prices_15m_q4_2025_de.parquet",
        "q4_15m_uplift_de.parquet",
    }
    if filename not in allowed:
        raise ValueError(f"Unexpected processed artifact requested: {filename}")
    return pd.read_parquet(DATA_DIR / filename, engine="pyarrow")


def resolve_extreme_day_presets(
    postmortems: dict[str, Any], daily_df: pd.DataFrame
) -> list[dict[str, str]]:
    """Dynamically resolve 4 distinct extreme-day preset dates from processed artifacts."""
    ens = daily_df[
        (daily_df["strategy"] == "ens_ewa")
        & (daily_df["regime"] == "realistic")
        & (daily_df["horizon_mode"] == "rolling")
    ].copy()

    best_date = str(postmortems["best_days"][0]["date"])
    worst_date = str(postmortems["worst_failure_days"][0]["date"])

    deep_neg_row = ens.sort_values("price_min_eur_mwh", ascending=True).iloc[0]
    deep_neg_date = str(deep_neg_row["date"])
    deep_neg_min = float(deep_neg_row["price_min_eur_mwh"])

    dunkel_candidates = ens[
        (ens["weather_regime"] == "Winter Dunkelflaute Spike")
        & (~ens["date"].isin([best_date, worst_date, deep_neg_date]))
    ].sort_values("price_max_eur_mwh", ascending=False)
    dunkel_row = dunkel_candidates.iloc[0]
    dunkel_date = str(dunkel_row["date"])
    dunkel_max = float(dunkel_row["price_max_eur_mwh"])

    best_net = float(postmortems["best_days"][0]["ens_ewa_net_eur"])
    worst_gap = float(postmortems["worst_failure_days"][0]["shortfall_vs_pf_matched_eur"])

    return [
        {
            "key": "best",
            "label": "Best Day",
            "date": best_date,
            "hint": f"{best_date}: +{best_net:,.0f} EUR/MW net cash (peak spike)",
        },
        {
            "key": "worst",
            "label": "Worst Failure",
            "date": worst_date,
            "hint": f"{worst_date}: -{worst_gap:,.0f} EUR/MW shortfall vs matched PF",
        },
        {
            "key": "neg_pv",
            "label": "Deep Neg PV",
            "date": deep_neg_date,
            "hint": f"{deep_neg_date}: {deep_neg_min:,.1f} EUR/MWh floor ({int(deep_neg_row['neg_price_hours'])} neg h)",
        },
        {
            "key": "dunkelflaute",
            "label": "Dunkelflaute",
            "date": dunkel_date,
            "hint": f"{dunkel_date}: next-highest spike at {dunkel_max:,.1f} EUR/MWh (top overall is Best Day)",
        },
    ]


# ---------------------------------------------------------------------------
# Styling, layout chrome, banners, cards, badges, and HTML tables
# ---------------------------------------------------------------------------
def inject_global_css() -> None:
    """Apply clean, airy institutional trading-desk CSS theme."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 1.5rem;
            max-width: 1320px;
        }
        [data-testid="stSidebar"] {
            background-color: #F6F8FA;
            border-right: 1px solid #E5E7EB;
        }
        [data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-radius: 8px;
            padding: 0.75rem 0.9rem;
            box-shadow: 0 1px 2px rgba(15, 76, 129, 0.04);
        }
        [data-testid="stMetricLabel"] p {
            font-size: 0.80rem;
            font-weight: 600;
            color: #4B5563;
            letter-spacing: 0.01em;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.30rem;
            font-weight: 700;
            color: #1F2937;
            line-height: 1.25;
        }
        div.stButton > button {
            white-space: nowrap;
            overflow: visible;
            text-overflow: clip;
            font-weight: 600;
            font-size: 0.84rem;
            padding: 0.45rem 0.55rem;
            border-radius: 6px;
            border: 1px solid #CBD5E1;
        }
        div.stButton > button:hover {
            border-color: #0F4C81;
            color: #0F4C81;
        }
        .de-hero-title {
            font-size: 1.85rem;
            font-weight: 750;
            color: #0F4C81;
            margin: 0 0 0.2rem 0;
            line-height: 1.2;
        }
        .de-hero-sub {
            font-size: 0.95rem;
            color: #4B5563;
            margin: 0 0 0.75rem 0;
        }
        .de-banner {
            background-color: #F0F5FA;
            border-left: 4px solid #0F4C81;
            border-top: 1px solid #DCE7F2;
            border-right: 1px solid #DCE7F2;
            border-bottom: 1px solid #DCE7F2;
            border-radius: 0 6px 6px 0;
            padding: 0.6rem 0.9rem;
            font-size: 0.82rem;
            color: #1F2937;
            line-height: 1.42;
            margin-bottom: 1.0rem;
        }
        .de-section-title {
            font-size: 1.18rem;
            font-weight: 700;
            color: #0F4C81;
            border-bottom: 2px solid #E5E7EB;
            padding-bottom: 0.28rem;
            margin: 1.25rem 0 0.65rem 0;
        }
        .de-card {
            background-color: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-radius: 8px;
            padding: 0.85rem 1.0rem;
            margin-bottom: 0.75rem;
        }
        .de-card-title {
            font-size: 0.95rem;
            font-weight: 700;
            color: #1F2937;
            margin: 0 0 0.35rem 0;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.5rem;
            flex-wrap: wrap;
        }
        .de-card-body {
            font-size: 0.84rem;
            color: #374151;
            line-height: 1.48;
            margin: 0;
        }
        .de-badge {
            display: inline-block;
            padding: 0.14rem 0.52rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.03em;
            white-space: nowrap;
        }
        .de-table-wrap {
            overflow-x: auto;
            border: 1px solid #E5E7EB;
            border-radius: 8px;
            margin: 0.35rem 0 0.85rem 0;
        }
        table.de-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 0.83rem;
            color: #1F2937;
            background-color: #FFFFFF;
        }
        table.de-table thead th {
            background-color: #F6F8FA;
            color: #0F4C81;
            font-weight: 700;
            padding: 0.55rem 0.65rem;
            border-bottom: 2px solid #D1D5DB;
            white-space: nowrap;
        }
        table.de-table tbody td {
            padding: 0.48rem 0.65rem;
            border-bottom: 1px solid #E5E7EB;
            vertical-align: top;
            line-height: 1.38;
        }
        table.de-table tbody tr:last-child td {
            border-bottom: none;
        }
        table.de-table tbody tr:nth-child(even) {
            background-color: #FAFBFC;
        }
        .de-gov-strip {
            display: flex;
            flex-wrap: wrap;
            gap: 0.65rem 1.25rem;
            background-color: #F6F8FA;
            border: 1px solid #E5E7EB;
            border-radius: 6px;
            padding: 0.5rem 0.85rem;
            font-size: 0.79rem;
            color: #374151;
            margin-top: 0.4rem;
            margin-bottom: 0.8rem;
        }
        .de-footer {
            margin-top: 2.0rem;
            padding-top: 0.75rem;
            border-top: 1px solid #D1D5DB;
            font-size: 0.78rem;
            color: #4B5563;
            text-align: center;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_meta(kpis: dict[str, Any]) -> None:
    """Render concise asset & governance context inside the shared sidebar."""
    lock = kpis.get("oos_lock", {})
    dom = kpis.get("dominance_audit", {})
    bat = kpis.get("battery", {})
    sha_short = str(lock.get("sha256", ""))[:12]
    with st.sidebar:
        st.markdown(
            f"""
            <div style="border-top:1px solid #D1D5DB;padding-top:0.75rem;margin-top:0.75rem;font-size:0.79rem;color:#374151;line-height:1.5;">
              <div style="font-weight:700;color:#0F4C81;margin-bottom:0.35rem;">Asset &amp; Audit Spec</div>
              <div><b>Zone:</b> {safe_text(kpis.get('bidding_zone', 'DE_LU'))} (DA Spot)</div>
              <div><b>Asset:</b> {safe_text(bat.get('power_mw', 1.0))} MW / {safe_text(bat.get('energy_mwh', 2.0))} MWh</div>
              <div><b>OOS Year:</b> {safe_text(kpis.get('oos_year', 2025))} (365 days)</div>
              <div><b>OOS Lock:</b> <code>{safe_text(lock.get('status', 'frozen'))}</code></div>
              <div><b>Lock SHA:</b> <code>{safe_text(sha_short)}...</code></div>
              <div><b>Daily PF Violations:</b> {safe_text(dom.get('daily_dominance_violations', 0))} / {safe_text(f"{dom.get('daily_evaluations', 0):,}")}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_header(title: str, subtitle: str, kpis: dict[str, Any] | None = None) -> None:
    """Render consistent page title, subtitle, DA-only honesty banner, and sidebar metadata."""
    inject_global_css()
    if kpis is not None:
        render_sidebar_meta(kpis)
    st.markdown(
        f"""
        <h1 class="de-hero-title">{safe_text(title)}</h1>
        <p class="de-hero-sub">{safe_text(subtitle)}</p>
        <div class="de-banner"><b>DA-Only Honesty Disclosure —</b> {safe_text(HONESTY_BANNER_TEXT)}</div>
        """,
        unsafe_allow_html=True,
    )


def render_section_heading(text: str) -> None:
    st.markdown(f'<h2 class="de-section-title">{safe_text(text)}</h2>', unsafe_allow_html=True)


def verdict_badge_html(verdict: str) -> str:
    label = str(verdict).strip().upper()
    bg, fg, border = VERDICT_STYLES.get(label, ("#F3F4F6", TEXT_DARK, "#9CA3AF"))
    return (
        f'<span class="de-badge" style="background:{bg};color:{fg};border:1px solid {border};">'
        f"{safe_text(label)}</span>"
    )


def _is_valid_hex_color(value: str) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 7
        and value.startswith("#")
        and all(ch in "0123456789abcdefABCDEF" for ch in value[1:])
    )


def render_info_card(
    title: str,
    body_lines: list[str],
    accent: str = NAVY,
    badge: str | None = None,
    badge_bg: str = "#EEF2F7",
    badge_fg: str = NAVY,
) -> None:
    """Render a border-accented card; escapes raw text title, badge, and every body line internally."""
    border_color = safe_color(accent)
    b_fg = safe_color(badge_fg, NAVY)
    b_bg = badge_bg if _is_valid_hex_color(badge_bg) else "#EEF2F7"
    badge_markup = ""
    if badge is not None:
        badge_markup = (
            f'<span class="de-badge" style="background:{b_bg};color:{b_fg};border:1px solid {b_fg};">'
            f"{safe_text(badge)}</span>"
        )
    body_markup = "<br>".join(safe_text(line) for line in body_lines)
    st.markdown(
        f"""
        <div class="de-card" style="border-left:4px solid {border_color};">
          <div class="de-card-title"><span>{safe_text(title)}</span>{badge_markup}</div>
          <p class="de-card-body">{body_markup}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_html_table(
    df: pd.DataFrame,
    alignments: list[str] | None = None,
    badge_col: str | None = None,
) -> None:
    """Render an HTML-escaped table with allowlisted alignments and optional verdict badge column."""
    cols = list(df.columns)
    if alignments is None or len(alignments) != len(cols):
        aligns = ["left"] * len(cols)
    else:
        aligns = [a if a in _ALLOWED_ALIGNMENTS else "left" for a in alignments]

    ths = "".join(
        f'<th style="text-align:{aligns[i]};">{safe_text(col)}</th>'
        for i, col in enumerate(cols)
    )
    rows_html: list[str] = []
    for row in df.itertuples(index=False, name=None):
        tds: list[str] = []
        for i, val in enumerate(row):
            if badge_col is not None and cols[i] == badge_col:
                cell = verdict_badge_html(str(val))
            else:
                cell = safe_text(val)
            tds.append(f'<td style="text-align:{aligns[i]};">{cell}</td>')
        rows_html.append(f"<tr>{''.join(tds)}</tr>")

    st.markdown(
        f'<div class="de-table-wrap"><table class="de-table"><thead><tr>{ths}</tr></thead>'
        f"<tbody>{''.join(rows_html)}</tbody></table></div>",
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    st.markdown(
        f'<div class="de-footer">{safe_text(VERBATIM_FOOTER_TEXT)}</div>',
        unsafe_allow_html=True,
    )


def apply_plotly_theme(
    fig: go.Figure,
    title: str | None = None,
    height: int = 380,
    top_margin: int = 80,
    bottom_margin: int = 50,
    left_margin: int = 62,
    right_margin: int = 26,
    show_horizontal_legend: bool = True,
    legend_y: float = 1.02,
    hovermode: str | None = "x unified",
) -> go.Figure:
    """Apply consistent plotly_white theme with Okabe-Ito colors and collision-free margins."""
    layout_kwargs: dict[str, Any] = {
        "template": "plotly_white",
        "colorway": OKABE_ITO_SEQUENCE,
        "height": height,
        "font": {"family": "Inter, -apple-system, BlinkMacSystemFont, sans-serif", "color": TEXT_DARK, "size": 12},
        "paper_bgcolor": BG_WHITE,
        "plot_bgcolor": BG_WHITE,
        "margin": {"t": top_margin, "b": bottom_margin, "l": left_margin, "r": right_margin},
    }
    if title is not None:
        layout_kwargs["title"] = {
            "text": escape_plotly_text(title),
            "x": 0.0,
            "xanchor": "left",
            "y": 0.98,
            "yanchor": "top",
            "font": {"size": 14, "color": NAVY},
        }
    if show_horizontal_legend:
        layout_kwargs["legend"] = {
            "orientation": "h",
            "yanchor": "bottom",
            "y": legend_y,
            "xanchor": "left",
            "x": 0.0,
            "bgcolor": "rgba(255,255,255,0.85)",
            "font": {"size": 11},
        }
    if hovermode is not None:
        layout_kwargs["hovermode"] = hovermode
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(showgrid=False, linecolor=BORDER_LIGHT, zeroline=False)
    fig.update_yaxes(gridcolor="#EEF2F6", linecolor=BORDER_LIGHT, zerolinecolor="#9CA3AF")
    return fig
