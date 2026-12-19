"""Page 5: Trader's Post-Mortem Notes (Top 3 Best & Top 3 Worst/Failure Days)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from utils import (
    NAVY,
    ORANGE,
    PURPLE,
    SKY,
    SLATE,
    TEAL,
    VERMILION,
    apply_plotly_theme,
    load_kpis_summary,
    load_parquet,
    load_trader_postmortems,
    render_footer,
    render_header,
    render_html_table,
    render_section_heading,
    safe_text,
)

st.set_page_config(
    page_title="Trader's Post-Mortem Notes | DE-LU BESS",
    page_icon="📝",
    layout="wide",
    initial_sidebar_state="expanded",
)

kpis = load_kpis_summary()
pm = load_trader_postmortems()
daily_df = load_parquet("daily_dispatch_2025_de.parquet")
hourly_df = load_parquet("hourly_dispatch_2025_de.parquet")
panel_df = load_parquet("panel_de.parquet")
ewa_df = load_parquet("ewa_weights_de.parquet")

render_header(
    title="Trader's Post-Mortem Notes (2025 Extreme Sessions)",
    subtitle=(
        "Top 3 realized-profit sessions and Top 3 matched-SOC PF shortfall days under the "
        "realistic rolling-horizon regime (RTE 85%, c_deg = 20 EUR/MWh, 1.5 cycles/day)."
    ),
    kpis=kpis,
)

st.caption(
    f"Selection rule: {pm.get('selection_note', '')} "
    "Open any date in Page 2 (Daily & Uncertainty Inspector) for full hourly SOC and CVaR80 dispatch bars."
)


def _build_postmortem_chart(iso_date: str) -> go.Figure:
    h_ens = hourly_df[
        (hourly_df["date"] == iso_date)
        & (hourly_df["regime"] == "realistic")
        & (hourly_df["strategy"] == "ens_ewa")
    ].sort_values("hour")
    p_day = panel_df[panel_df["date"] == iso_date].sort_values("hour")
    hours = h_ens["hour"].to_numpy()

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        row_heights=[0.57, 0.43],
    )
    fig.add_trace(
        go.Scatter(x=hours, y=h_ens["p90_eur_mwh"], mode="lines", line={"width": 0}, showlegend=False, hoverinfo="skip"),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=hours,
            y=h_ens["p10_eur_mwh"],
            mode="lines",
            line={"width": 0},
            fill="tonexty",
            fillcolor="rgba(86, 180, 233, 0.25)",
            name="[P10, P90]",
            hovertemplate="P10: %{y:,.1f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=hours,
            y=h_ens["price_da_eur_mwh"],
            mode="lines+markers",
            marker={"size": 4},
            line={"color": SLATE, "width": 2.1},
            name="Realized DA",
            hovertemplate="%{y:,.1f} EUR/MWh<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=hours,
            y=h_ens["forecast_price_eur_mwh"],
            mode="lines",
            line={"color": NAVY, "width": 2.0, "dash": "dash"},
            name="ens_ewa Fcst",
            hovertemplate="%{y:,.1f} EUR/MWh<extra></extra>",
        ),
        row=1,
        col=1,
    )
    # Mark active charge/discharge hours on realized DA curve
    ch_mask = h_ens["p_ch_mw"] > 0.1
    dis_mask = h_ens["p_dis_mw"] > 0.1
    if bool(ch_mask.any()):
        fig.add_trace(
            go.Scatter(
                x=h_ens.loc[ch_mask, "hour"],
                y=h_ens.loc[ch_mask, "price_da_eur_mwh"],
                mode="markers",
                marker={"size": 7, "color": TEAL, "symbol": "triangle-down"},
                name="Charge",
                hovertemplate="Charge h%{x}: %{y:,.1f} EUR/MWh<extra></extra>",
            ),
            row=1,
            col=1,
        )
    if bool(dis_mask.any()):
        fig.add_trace(
            go.Scatter(
                x=h_ens.loc[dis_mask, "hour"],
                y=h_ens.loc[dis_mask, "price_da_eur_mwh"],
                mode="markers",
                marker={"size": 7, "color": VERMILION, "symbol": "triangle-up"},
                name="Discharge",
                hovertemplate="Discharge h%{x}: %{y:,.1f} EUR/MWh<extra></extra>",
            ),
            row=1,
            col=1,
        )
    # Fundamentals: Solar, Wind Total, Load
    fig.add_trace(
        go.Scatter(
            x=p_day["hour"],
            y=p_day["solar_mw"] / 1000.0,
            mode="lines",
            stackgroup="gen",
            line={"width": 0.5, "color": ORANGE},
            fillcolor="rgba(230, 159, 0, 0.55)",
            name="Solar (GW)",
            hovertemplate="%{y:.1f} GW<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=p_day["hour"],
            y=p_day["wind_total_mw"] / 1000.0,
            mode="lines",
            stackgroup="gen",
            line={"width": 0.5, "color": SKY},
            fillcolor="rgba(86, 180, 233, 0.58)",
            name="Wind (GW)",
            hovertemplate="%{y:.1f} GW<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=p_day["hour"],
            y=p_day["load_forecast_mw"] / 1000.0,
            mode="lines",
            line={"color": "#1F2937", "width": 2.0},
            name="Load (GW)",
            hovertemplate="%{y:.1f} GW<extra></extra>",
        ),
        row=2,
        col=1,
    )

    apply_plotly_theme(
        fig,
        title=f"{iso_date} — Price, Forecast & Fundamentals",
        height=365,
        top_margin=104,
        bottom_margin=38,
        left_margin=54,
        right_margin=16,
        legend_y=1.038,
    )
    fig.update_yaxes(title_text="EUR/MWh", row=1, col=1)
    fig.update_yaxes(title_text="GW", rangemode="tozero", row=2, col=1)
    fig.update_xaxes(title_text="Hour (DE-LU)", dtick=3, range=[-0.6, 23.6], row=2, col=1)
    return fig


def _render_entry_card(entry: dict[str, object], is_best: bool) -> None:
    accent = TEAL if is_best else VERMILION
    badge_bg = "#E6F6F1" if is_best else "#FDEEE6"
    badge_fg = "#00664B" if is_best else "#9A3412"
    ens_cash = float(entry["ens_ewa_net_eur"])
    sto_cash = float(entry["stochastic_ewa_net_eur"])
    pf_cash = float(entry["pf_matched_net_eur"])
    ens_tot = float(entry["ens_ewa_total_value_eur"])
    pf_tot = float(entry["pf_matched_total_value_eur"])
    gap_tot = float(entry["shortfall_vs_pf_matched_eur"])
    conf = float(entry["confidence_score"])
    w = entry.get("ewa_weights", {})

    # Extra honest diagnostic lines computed purely from JSON/Parquet fields (independent flags)
    extra_notes: list[str] = []
    if sto_cash - ens_cash > 20.0:
        sto_tv_rows = daily_df[
            (daily_df["date"] == str(entry["date"]))
            & (daily_df["regime"] == "realistic")
            & (daily_df["horizon_mode"] == "rolling")
            & (daily_df["strategy"] == "stochastic_ewa")
        ]
        sto_tv_txt = ""
        if not sto_tv_rows.empty:
            sto_tv = float(sto_tv_rows.iloc[0]["total_value_eur"])
            sto_tv_txt = (
                f" Total value incl. terminal SOC delta: stochastic_ewa {sto_tv:,.1f} vs "
                f"ens_ewa {ens_tot:,.1f} EUR/MW ({sto_tv - ens_tot:+.1f} EUR/MW)."
            )
        extra_notes.append(
            f'<div style="margin-top:0.45rem;padding:0.4rem 0.6rem;background:#F5EFF7;'
            f'border-left:3px solid {PURPLE};border-radius:0 4px 4px 0;font-size:0.79rem;color:#1F2937;">'
            f"<b>CVaR80 Cash vs SOC Note:</b> stochastic_ewa earned "
            f"{safe_text(f'{sto_cash - ens_cash:+.1f}')} EUR/MW higher cash net than ens_ewa "
            f"({safe_text(f'{sto_cash:,.1f}')} vs {safe_text(f'{ens_cash:,.1f}')} EUR/MW) on this day."
            f"{safe_text(sto_tv_txt)}</div>"
        )
    if conf < 40.0:
        ewa_rows = ewa_df[ewa_df["date"] == str(entry["date"])]
        exp_std_raw = (
            float(ewa_rows.iloc[0]["expert_std_mean_eur_mwh"])
            if not ewa_rows.empty
            else float(entry["expert_std_mean_eur_mwh"])
        )
        expert_std_txt = f"{exp_std_raw:.1f}"
        extra_notes.append(
            f'<div style="margin-top:0.45rem;padding:0.4rem 0.6rem;background:#FEF3C7;'
            f'border-left:3px solid {ORANGE};border-radius:0 4px 4px 0;font-size:0.79rem;color:#1F2937;">'
            f"<b>Low Causal Confidence Flag:</b> Confidence fell to {safe_text(f'{conf:.1f}')}/100 "
            f"(expert disagreement std = {safe_text(expert_std_txt)} EUR/MWh) "
            f"— strictly causal D-1 warning before delivery.</div>"
        )
    extra_note = "".join(extra_notes)

    w_text = (
        f"short {float(w.get('lear_short', 0.0)):.1%} · "
        f"long {float(w.get('lear_long', 0.0)):.1%} · "
        f"lgbm {float(w.get('lgbm', 0.0)):.1%}"
    )

    st.markdown(
        f"""
        <div class="de-card" style="border-left:4px solid {accent};">
          <div class="de-card-title">
            <span>#{safe_text(entry['rank'])} · {safe_text(entry['date'])} ({safe_text(entry['season'])})</span>
            <span class="de-badge" style="background:{badge_bg};color:{badge_fg};border:1px solid {accent};">
              {safe_text(entry['weather_regime'])}
            </span>
          </div>
          <div style="font-size:0.86rem;font-weight:700;color:{NAVY};margin-bottom:0.45rem;">
            {safe_text(entry['headline'])}
          </div>
          <div style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:0.35rem 0.6rem;
                      background:#F6F8FA;border-radius:6px;padding:0.5rem 0.65rem;margin-bottom:0.5rem;
                      font-size:0.78rem;color:#1F2937;">
            <div><b>ens_ewa Cash:</b><br>{safe_text(f"{ens_cash:,.1f}")} EUR</div>
            <div><b>CVaR80 Cash:</b><br>{safe_text(f"{sto_cash:,.1f}")} EUR</div>
            <div><b>PF Matched Cash:</b><br>{safe_text(f"{pf_cash:,.1f}")} EUR</div>
            <div><b>Total Value:</b><br>{safe_text(f"{ens_tot:,.1f}")} vs {safe_text(f"{pf_tot:,.1f}")}</div>
            <div><b>Shortfall (TV):</b><br>{safe_text(f"{gap_tot:,.1f}")} EUR</div>
            <div><b>Confidence:</b><br>{safe_text(f"{conf:.1f}")} / 100</div>
          </div>
          <p class="de-card-body">{safe_text(entry['trader_commentary'])}</p>
          <div style="margin-top:0.42rem;font-size:0.76rem;color:#4B5563;">
            <b>Price Range:</b> {safe_text(f"{float(entry['price_min_eur_mwh']):,.1f}")} to {safe_text(f"{float(entry['price_max_eur_mwh']):,.1f}")} EUR/MWh
            ({safe_text(f"{float(entry['price_spread_eur_mwh']):,.1f}")} spread, {safe_text(entry['neg_price_hours'])} neg h) |
            <b>EWA:</b> {safe_text(w_text)}
          </div>
          {extra_note}
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Summary overview table (all 6 post-mortem sessions)
# ---------------------------------------------------------------------------
render_section_heading("Summary Comparison — Best vs Worst / Failure Sessions")
all_entries = [(e, "BEST") for e in pm["best_days"]] + [(e, "FAILURE") for e in pm["worst_failure_days"]]
ov_df = pd.DataFrame(
    [
        {
            "Bucket": "PASS" if tag == "BEST" else "FAIL",
            "Rank": f"#{e['rank']} ({tag})",
            "Date": e["date"],
            "Weather Regime": e["weather_regime"],
            "Spread (EUR/MWh)": f"{float(e['price_spread_eur_mwh']):,.1f}",
            "ens_ewa Cash": f"{float(e['ens_ewa_net_eur']):,.1f}",
            "CVaR80 Cash": f"{float(e['stochastic_ewa_net_eur']):,.1f}",
            "TV Shortfall": f"{float(e['shortfall_vs_pf_matched_eur']):,.1f}",
            "Confidence": f"{float(e['confidence_score']):.1f}",
        }
        for e, tag in all_entries
    ]
)
render_html_table(
    ov_df,
    alignments=["center", "left", "center", "left", "right", "right", "right", "right", "right"],
    badge_col="Bucket",
)

# ---------------------------------------------------------------------------
# Top 3 Best Days
# ---------------------------------------------------------------------------
render_section_heading("Top 3 Best Realized-Profit Days (2025)")
for entry in pm["best_days"]:
    col_ch, col_tx = st.columns([1.3, 1.0])
    with col_ch:
        st.plotly_chart(_build_postmortem_chart(str(entry["date"])), width="stretch", theme=None)
    with col_tx:
        _render_entry_card(entry, is_best=True)

# ---------------------------------------------------------------------------
# Top 3 Worst / Failure Days
# ---------------------------------------------------------------------------
render_section_heading("Top 3 Worst / Matched-SOC PF Shortfall Days (2025)")
for entry in pm["worst_failure_days"]:
    col_ch, col_tx = st.columns([1.3, 1.0])
    with col_ch:
        st.plotly_chart(_build_postmortem_chart(str(entry["date"])), width="stretch", theme=None)
    with col_tx:
        _render_entry_card(entry, is_best=False)

render_footer()
