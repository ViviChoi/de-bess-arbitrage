"""Page 1: DE-LU Executive Cockpit."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from utils import (
    BORDER_LIGHT,
    MONTH_NAMES,
    NAVY,
    ORANGE,
    SLATE,
    STRATEGY_COLORS,
    STRATEGY_LABELS,
    TEAL,
    TEXT_DARK,
    apply_plotly_theme,
    escape_plotly_text,
    load_kpis_summary,
    load_parquet,
    render_footer,
    render_header,
    render_html_table,
    render_section_heading,
    safe_https_url,
    safe_text,
    validate_session_choice,
)

st.set_page_config(
    page_title="DE-LU Executive Cockpit | BESS Arbitrage",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

kpis = load_kpis_summary()
ann_df = load_parquet("annual_performance_de.parquet")
daily_df = load_parquet("daily_dispatch_2025_de.parquet")
frontier_df = load_parquet("cycling_frontier_de.parquet")
verdicts_df = load_parquet("hypotheses_verdicts.parquet")

render_header(
    title="Germany (DE-LU) BESS Day-Ahead Executive Cockpit",
    subtitle=(
        "2025 out-of-sample evaluation of ENTSO-E DA arbitrage across 10 strategies, "
        "rolling horizon SOC carry-over, and cycling-degradation sensitivity."
    ),
    kpis=kpis,
)

# ---------------------------------------------------------------------------
# Interactive controls (validated session state; exact float64 frontier keys)
# ---------------------------------------------------------------------------
valid_regimes = ["realistic", "ideal"]
valid_c_degs = sorted(float(x) for x in frontier_df["c_deg_eur_mwh"].unique().tolist())
valid_cycles = sorted(float(x) for x in frontier_df["max_daily_cycles"].unique().tolist())

validate_session_choice("home_regime", valid_regimes, "realistic")
validate_session_choice("home_c_deg", valid_c_degs, 20.0)
validate_session_choice("home_max_cycles", valid_cycles, 1.5)

c1, c2, c3 = st.columns([1.35, 1.0, 1.0])
with c1:
    regime = st.radio(
        "Dispatch Regime",
        options=valid_regimes,
        format_func=lambda r: "Realistic (RTE 85%)" if r == "realistic" else "Ideal (RTE 90%, c_deg = 0)",
        horizontal=True,
        key="home_regime",
    )
is_realistic = regime == "realistic"
with c2:
    c_deg_sel = st.selectbox(
        "Degradation Cost c_deg (EUR/MWh)",
        options=valid_c_degs,
        format_func=lambda v: f"{v:.0f} EUR/MWh",
        key="home_c_deg",
        disabled=not is_realistic,
        help="Active in Realistic mode (RTE 85% cycling frontier grid).",
    )
with c3:
    max_cyc_sel = st.selectbox(
        "Max Daily Cycles (EFC/day)",
        options=valid_cycles,
        format_func=lambda v: f"{v:.1f} cycles/day",
        key="home_max_cycles",
        disabled=not is_realistic,
        help="Active in Realistic mode (RTE 85% cycling frontier grid).",
    )

# Resolve active metrics strictly from precomputed artifacts
ann_roll = ann_df[(ann_df["regime"] == regime) & (ann_df["horizon_mode"] == "rolling")].set_index("strategy")

if is_realistic:
    fr_cell = frontier_df[
        np.isclose(frontier_df["c_deg_eur_mwh"], float(c_deg_sel), atol=1e-9)
        & np.isclose(frontier_df["max_daily_cycles"], float(max_cyc_sel), atol=1e-9)
    ].set_index("strategy")
    ens_net = float(fr_cell.loc["ens_ewa", "net_revenue_eur_mw_yr"])
    ens_cap = float(fr_cell.loc["ens_ewa", "capture_rate_vs_pf"]) * 100.0
    ens_efc = float(fr_cell.loc["ens_ewa", "efc"])
    pf_net = float(fr_cell.loc["perfect_foresight", "net_revenue_eur_mw_yr"])
    pf_efc = float(fr_cell.loc["perfect_foresight", "efc"])
    stoch_net = float(fr_cell.loc["stochastic_ewa", "net_revenue_eur_mw_yr"])
    is_baseline_cell = bool(
        np.isclose(float(c_deg_sel), 20.0, atol=1e-9)
        and np.isclose(float(max_cyc_sel), 1.5, atol=1e-9)
    )
    if is_baseline_cell:
        bench_label = "lear_vanilla"
        bench_cap = float(ann_roll.loc["lear_vanilla", "capture_rate_vs_pf"]) * 100.0
    else:
        bench_label = "rule_quantile"
        bench_cap = float(fr_cell.loc["rule_quantile", "capture_rate_vs_pf"]) * 100.0
    regime_note = (
        f"Active cell: RTE 85%, c_deg = {c_deg_sel:.0f} EUR/MWh, cap = {max_cyc_sel:.1f} cycles/day "
        f"(stochastic_ewa net = {stoch_net:,.0f} EUR/MW/yr)."
    )
else:
    ens_net = float(ann_roll.loc["ens_ewa", "net_revenue_eur_mw_yr"])
    ens_cap = float(ann_roll.loc["ens_ewa", "capture_rate_vs_pf"]) * 100.0
    ens_efc = float(ann_roll.loc["ens_ewa", "efc"])
    pf_net = float(ann_roll.loc["perfect_foresight", "net_revenue_eur_mw_yr"])
    pf_efc = float(ann_roll.loc["perfect_foresight", "efc"])
    stoch_net = float(ann_roll.loc["stochastic_ewa", "net_revenue_eur_mw_yr"])
    bench_label = "lear_vanilla"
    bench_cap = float(ann_roll.loc["lear_vanilla", "capture_rate_vs_pf"]) * 100.0
    regime_note = (
        "Ideal regime uses RTE 90%, c_deg = 0 EUR/MWh, cap = 1.5 cycles/day "
        f"(frontier grid is precomputed at RTE 85%; stochastic_ewa net = {stoch_net:,.0f} EUR/MW/yr)."
    )

ens_mae = float(ann_roll.loc["ens_ewa", "mae_eur_mwh"])
ens_rmae = float(ann_roll.loc["ens_ewa", "rmae"])
naive_mae = float(ann_roll.loc["naive", "mae_eur_mwh"])
gap_vs_pf = ens_net - pf_net
cap_delta = ens_cap - bench_cap
efc_delta = ens_efc - pf_efc
mae_delta = ens_mae - naive_mae

st.caption(regime_note)

# ---------------------------------------------------------------------------
# KPI Strip (verified MetricColor semantics via delta_color="inverse")
# ---------------------------------------------------------------------------
m1, m2, m3, m4, m5 = st.columns(5)
with m1:
    st.metric(
        "ens_ewa Net Revenue",
        f"{ens_net:,.0f} EUR",
        delta=f"{gap_vs_pf:,.0f} EUR vs PF",
        delta_color="normal",
        help="Annual net arbitrage cash flow per MW (EUR/MW/yr) after wear cost.",
    )
with m2:
    st.metric(
        "Capture Rate vs PF",
        f"{ens_cap:.2f}%",
        delta=f"{cap_delta:+.2f} pp vs {'vanilla' if bench_label == 'lear_vanilla' else 'rule'}",
        delta_color="normal",
        help=f"Ratio of ens_ewa annual net revenue to Perfect Foresight (delta vs {bench_label}).",
    )
with m3:
    st.metric(
        "PF Upper Bound",
        f"{pf_net:,.0f} EUR",
        delta=f"{pf_efc:.1f} EFC/yr",
        delta_color="off",
        help="Oracle Perfect Foresight rolling-horizon upper bound (EUR/MW/yr).",
    )
with m4:
    st.metric(
        "ens_ewa Cycling (EFC)",
        f"{ens_efc:.1f} EFC",
        delta=f"{efc_delta:+.1f} vs PF",
        delta_color="inverse",
        help="Equivalent Full Cycles per year (lower cycling reduces wear; inverse delta coloring).",
    )
with m5:
    st.metric(
        "MAE (EUR/MWh)",
        f"{ens_mae:.2f}",
        delta=f"{mae_delta:+.2f} vs naive",
        delta_color="inverse",
        help=f"ens_ewa 2025 out-of-sample hourly MAE in EUR/MWh (rMAE = {ens_rmae:.3f}; lower error is better).",
    )

# Governance strip
dom = kpis["dominance_audit"]
lock = kpis["oos_lock"]
st.markdown(
    f"""
    <div class="de-gov-strip">
      <span><b>OOS Calibration Lock:</b> <code>{safe_text(lock['status'])}</code></span>
      <span><b>Daily PF Dominance Violations:</b> {safe_text(dom['daily_dominance_violations'])} / {safe_text(f"{dom['daily_evaluations']:,}")}</span>
      <span><b>Annual PF Checks Passed:</b> {safe_text(sum(1 for x in dom['annual_pf_checks'] if x['at_or_below_pf']))} / {safe_text(len(dom['annual_pf_checks']))}</span>
      <span><b>Active Pinball Band:</b> {safe_text(f"{float(kpis['headline_kpis']['ens_ewa_pinball_band_eur_mwh']):.2f}")} EUR/MWh</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# H1-H4 Hypothesis Scorecard
# ---------------------------------------------------------------------------
render_section_heading("Pre-Registered Hypothesis Scorecard (H1–H4)")

hv_display = pd.DataFrame(
    {
        "ID": verdicts_df["hypothesis_id"],
        "Hypothesis": verdicts_df["short_name"],
        "Verdict": verdicts_df["verdict"],
        "Primary": [
            f"{row.primary_value:,.2f}%" if row.unit == "%" else f"{row.primary_value:,.0f} EUR"
            for row in verdicts_df.itertuples(index=False)
        ],
        "Benchmark": [
            f"{row.benchmark_value:,.2f}%" if row.unit == "%" else f"{row.benchmark_value:,.0f} EUR"
            for row in verdicts_df.itertuples(index=False)
        ],
        "Delta": [
            f"{row.delta_value:+,.2f} pp" if row.unit == "%" else f"{row.delta_value:+,.0f} EUR"
            for row in verdicts_df.itertuples(index=False)
        ],
        "Evidence Summary": verdicts_df["summary"],
    }
)
render_html_table(
    hv_display,
    alignments=["center", "left", "center", "right", "right", "right", "left"],
    badge_col="Verdict",
)

# ---------------------------------------------------------------------------
# Monthly Net Revenue Across Strategies (baseline 1.5 cycles/day)
# ---------------------------------------------------------------------------
render_section_heading("Monthly Net Revenue by Strategy (2025, 1.5 cycles/day Baseline)")

plot_strategies = [
    "perfect_foresight",
    "ens_ewa",
    "stochastic_ewa",
    "lgbm",
    "lear_vanilla",
    "naive",
    "rule_quantile",
]
monthly = (
    daily_df[
        (daily_df["regime"] == regime)
        & (daily_df["horizon_mode"] == "rolling")
        & (daily_df["strategy"].isin(plot_strategies))
    ]
    .groupby(["month", "strategy"], as_index=False)["net_profit_eur"]
    .sum()
)

fig_monthly = go.Figure()
for strat in plot_strategies:
    sub = monthly[monthly["strategy"] == strat].sort_values("month")
    x_labels = [MONTH_NAMES[int(m) - 1] for m in sub["month"]]
    fig_monthly.add_trace(
        go.Bar(
            x=x_labels,
            y=sub["net_profit_eur"],
            name=escape_plotly_text(STRATEGY_LABELS[strat]),
            marker_color=STRATEGY_COLORS[strat],
            hovertemplate=f"{escape_plotly_text(STRATEGY_LABELS[strat])}: %{{y:,.0f}} EUR/MW<extra></extra>",
        )
    )

fig_monthly.update_layout(barmode="group")
apply_plotly_theme(
    fig_monthly,
    title=f"Monthly Realized Net Cash Revenue ({'Realistic RTE 85%, c_deg=20' if is_realistic else 'Ideal RTE 90%, c_deg=0'})",
    height=420,
    top_margin=102,
    bottom_margin=52,
    legend_y=1.03,
)
fig_monthly.update_yaxes(title_text="Net Revenue (EUR/MW/month)", rangemode="tozero")
st.plotly_chart(fig_monthly, width="stretch", theme=None)
st.caption(
    "Note: Monthly strategy breakdown reflects the baseline rolling-horizon dispatch at 1.5 cycles/day "
    "(the 12-cell c_deg × max_daily_cycles frontier stores annual totals; inspect Page 4 for the full grid)."
)

# ---------------------------------------------------------------------------
# German DA-Only vs Full-Stack Reality Check (from kpis_summary.json)
# ---------------------------------------------------------------------------
render_section_heading("German DA-Only vs Multi-Market Revenue Stack Reality Check")

bench = kpis["benchmarks_de"]
rev_ctx = bench["revenue_stack_context"]
da_info = rev_ctx["da_only_arbitrage"]
full_info = rev_ctx["full_stack_reference"]
low_full = float(full_info["low_eur_mw_yr"])
high_full = float(full_info["high_eur_mw_yr"])
pf_real_headline = float(kpis["headline_kpis"]["realistic"]["pf_net_eur_mw_yr"])
ens_real_headline = float(kpis["headline_kpis"]["realistic"]["ens_ewa_net_eur_mw_yr"])
ens_ideal_headline = float(kpis["headline_kpis"]["ideal"]["ens_ewa_net_eur_mw_yr"])

col_chart, col_ctx = st.columns([1.35, 1.0])
with col_chart:
    fig_stack = go.Figure()
    # Indicative full-stack horizontal band
    fig_stack.add_trace(
        go.Bar(
            y=["Full-Stack DE 2h<br>(indicative gross)"],
            x=[high_full - low_full],
            base=[low_full],
            orientation="h",
            marker_color="rgba(230, 159, 0, 0.45)",
            marker_line={"color": ORANGE, "width": 2},
            name="Public Indicative Range (Gross)",
            hovertemplate=(
                f"Indicative gross band: {low_full:,.0f}–{high_full:,.0f} EUR/MW/yr<extra></extra>"
            ),
        )
    )
    fig_stack.add_trace(
        go.Bar(
            y=["DA-Only PF (2025,<br>Realistic net)"],
            x=[pf_real_headline],
            orientation="h",
            marker_color=SLATE,
            name="DA-Only PF (Net)",
            hovertemplate="%{x:,.0f} EUR/MW/yr<extra></extra>",
        )
    )
    fig_stack.add_trace(
        go.Bar(
            y=["DA-Only ens_ewa (2025,<br>Realistic net)"],
            x=[ens_real_headline],
            orientation="h",
            marker_color=NAVY,
            name="DA-Only ens_ewa (Realistic Net)",
            hovertemplate="%{x:,.0f} EUR/MW/yr<extra></extra>",
        )
    )
    fig_stack.add_trace(
        go.Bar(
            y=["DA-Only ens_ewa (2025,<br>Ideal gross)"],
            x=[ens_ideal_headline],
            orientation="h",
            marker_color=TEAL,
            name="DA-Only ens_ewa (Ideal, c_deg=0)",
            hovertemplate="%{x:,.0f} EUR/MW/yr<extra></extra>",
        )
    )
    fig_stack.add_annotation(
        x=(low_full + high_full) / 2.0,
        y="Full-Stack DE 2h<br>(indicative gross)",
        text=f"{low_full / 1000:.0f}k–{high_full / 1000:.0f}k EUR/MW/yr",
        showarrow=False,
        font={"size": 11, "color": TEXT_DARK, "family": "Inter, sans-serif"},
    )
    apply_plotly_theme(
        fig_stack,
        title="Scope Gap: Simulated DA-Only vs Commercial Multi-Market Stack",
        height=345,
        top_margin=120,
        bottom_margin=48,
        left_margin=168,
        legend_y=1.04,
        hovermode="closest",
    )
    fig_stack.update_xaxes(
        title_text="Annual Revenue (EUR/MW/year)",
        range=[0, max(high_full * 1.12, 275000)],
        showgrid=True,
        gridcolor="#EEF2F6",
    )
    fig_stack.update_yaxes(showgrid=False, linecolor=BORDER_LIGHT)
    st.plotly_chart(fig_stack, width="stretch", theme=None)

with col_ctx:
    sources_html = "".join(
        f'<li style="margin-bottom:0.28rem;">'
        f'<a href="{safe_https_url(src["url"])}" target="_blank" rel="noopener noreferrer" '
        f'style="color:{NAVY};font-weight:600;text-decoration:none;">{safe_text(src["name"])}</a>'
        f" — {safe_text(src['role'])}</li>"
        for src in rev_ctx.get("sources", [])
    )
    st.markdown(
        f'<div class="de-card" style="border-left:4px solid {ORANGE};">'
        f'<div class="de-card-title"><span>{safe_text(bench.get("asset_profile", "1 MW / 2 MWh BESS, DE-LU"))}</span></div>'
        f'<p class="de-card-body">'
        f'<b>{safe_text(da_info.get("label", "Pure DA arbitrage"))}:</b> {safe_text(da_info.get("notes", ""))}'
        f"<br><br>"
        f'<b>{safe_text(full_info.get("label", "Multi-market stack"))}:</b> {safe_text(full_info.get("notes", ""))}'
        f"</p></div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="de-card" style="border-left:4px solid {NAVY};">'
        f'<div class="de-card-title"><span>Public Reference Sources</span></div>'
        f'<ul style="margin:0.15rem 0 0 1.1rem;padding:0;font-size:0.81rem;color:#374151;line-height:1.4;">'
        f"{sources_html}</ul></div>",
        unsafe_allow_html=True,
    )

render_footer()
