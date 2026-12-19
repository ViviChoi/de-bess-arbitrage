"""Page 4: German Market Dynamics (2024 vs 2025 EEG §51, Q4 15-min MTU & Cycling Frontier)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from utils import (
    MONTH_NAMES,
    NAVY,
    ORANGE,
    SKY,
    STRATEGY_LABELS,
    TEAL,
    TEXT_DARK,
    VERMILION,
    apply_plotly_theme,
    contrast_text_color,
    escape_plotly_text,
    lerp_hex_color,
    load_kpis_summary,
    load_parquet,
    render_footer,
    render_header,
    render_html_table,
    render_section_heading,
    validate_session_choice,
)

st.set_page_config(
    page_title="German Market Dynamics | DE-LU BESS",
    page_icon="🇩🇪",
    layout="wide",
    initial_sidebar_state="expanded",
)

kpis = load_kpis_summary()
cmp_df = load_parquet("de_2024_vs_2025.parquet")
q4_df = load_parquet("q4_15m_uplift_de.parquet")
fr_df = load_parquet("cycling_frontier_de.parquet")

render_header(
    title="German Market Dynamics: 2024 vs 2025, Q4 15-min MTU & Cycling Frontier",
    subtitle=(
        "Structural evolution of DE-LU negative prices and EEG §51 blocks, "
        "Q4 2025 SDAC 15-minute settlement uplift bounds, and the 12-cell degradation-cycling frontier."
    ),
    kpis=kpis,
)

# ---------------------------------------------------------------------------
# Section 1: 2024 vs 2025 Negative Prices, EEG §51 & PF Revenue
# ---------------------------------------------------------------------------
render_section_heading("2024 vs 2025 Structural Evolution (Negative Prices, EEG §51 >= 4h & PF Revenue)")

s24 = kpis["de_2024_vs_2025_summary"]["2024"]
s25 = kpis["de_2024_vs_2025_summary"]["2025"]

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.metric(
        "2025 Negative Hours",
        f"{int(s25['neg_hours']):,} h",
        delta=f"{int(s25['neg_hours']) - int(s24['neg_hours']):+d} h vs 2024 ({int(s24['neg_hours'])})",
        delta_color="off",
        help="Hours with DE-LU DA clearing price strictly below 0 EUR/MWh (neutral sign across market participants).",
    )
with k2:
    st.metric(
        "EEG §51 >= 4h Blocks",
        f"{int(s25['eeg_blocks_ge4h'])}",
        delta=f"{int(s25['eeg_blocks_ge4h']) - int(s24['eeg_blocks_ge4h']):+d} vs 2024 ({int(s24['eeg_blocks_ge4h'])})",
        delta_color="off",
        help="Consecutive negative-price runs of >= 4 hours (relevant to legacy EEG §51 curtailment rules; neutral sign).",
    )
with k3:
    st.metric(
        "Mean Daily Spread",
        f"{float(s25['mean_daily_spread_eur_mwh']):.1f} EUR/MWh",
        delta=f"{float(s25['mean_daily_spread_eur_mwh']) - float(s24['mean_daily_spread_eur_mwh']):+.1f} vs 2024",
        delta_color="normal",
    )
with k4:
    pf_pct = (float(s25["pf_realistic_net_eur_mw"]) / float(s24["pf_realistic_net_eur_mw"]) - 1.0) * 100.0
    st.metric(
        "PF Realistic Net Rev",
        f"{float(s25['pf_realistic_net_eur_mw']):,.0f} EUR",
        delta=f"{pf_pct:+.1f}% vs 2024 ({float(s24['pf_realistic_net_eur_mw']):,.0f})",
        delta_color="normal",
    )

cmp_m = cmp_df[cmp_df["month"] > 0].sort_values(["year", "month"])
c_24 = cmp_m[cmp_m["year"] == 2024].sort_values("month")
c_25 = cmp_m[cmp_m["year"] == 2025].sort_values("month")

col_neg, col_eeg, col_pf = st.columns(3)
with col_neg:
    fig_neg = go.Figure()
    fig_neg.add_trace(go.Bar(x=MONTH_NAMES, y=c_24["neg_hours"], name="2024", marker_color=SKY))
    fig_neg.add_trace(go.Bar(x=MONTH_NAMES, y=c_25["neg_hours"], name="2025", marker_color=NAVY))
    fig_neg.update_layout(barmode="group")
    apply_plotly_theme(fig_neg, title="Monthly Negative-Price Hours", height=325, top_margin=82, left_margin=50, right_margin=16)
    fig_neg.update_yaxes(title_text="Hours", rangemode="tozero")
    st.plotly_chart(fig_neg, width="stretch", theme=None)

with col_eeg:
    fig_eeg = go.Figure()
    fig_eeg.add_trace(go.Bar(x=MONTH_NAMES, y=c_24["eeg_blocks_ge4h"], name="2024", marker_color=SKY))
    fig_eeg.add_trace(go.Bar(x=MONTH_NAMES, y=c_25["eeg_blocks_ge4h"], name="2025", marker_color=VERMILION))
    fig_eeg.update_layout(barmode="group")
    apply_plotly_theme(fig_eeg, title="EEG §51 >= 4h Neg Blocks", height=325, top_margin=82, left_margin=50, right_margin=16)
    fig_eeg.update_yaxes(title_text="Blocks", rangemode="tozero")
    st.plotly_chart(fig_eeg, width="stretch", theme=None)

with col_pf:
    fig_pf = go.Figure()
    fig_pf.add_trace(go.Bar(x=MONTH_NAMES, y=c_24["pf_realistic_net_eur_mw"], name="2024", marker_color=SKY))
    fig_pf.add_trace(go.Bar(x=MONTH_NAMES, y=c_25["pf_realistic_net_eur_mw"], name="2025", marker_color=TEAL))
    fig_pf.update_layout(barmode="group")
    apply_plotly_theme(fig_pf, title="PF Realistic Net Rev (EUR/MW)", height=325, top_margin=82, left_margin=58, right_margin=16)
    fig_pf.update_yaxes(title_text="EUR/MW", rangemode="tozero")
    st.plotly_chart(fig_pf, width="stretch", theme=None)

# ---------------------------------------------------------------------------
# Section 2: Q4 2025 SDAC 15-min vs 60-min MTU Uplift
# ---------------------------------------------------------------------------
render_section_heading("Q4 2025 SDAC 15-min vs 60-min Settlement Uplift (Oct–Dec 2025)")

validate_session_choice("dyn_q4_regime", ["realistic", "ideal"], "realistic")
validate_session_choice("dyn_q4_daily_strat", ["perfect_foresight", "d1_persistence"], "perfect_foresight")

qc1, qc2 = st.columns(2)
with qc1:
    q4_regime = st.radio(
        "Q4 2025 Regime",
        options=["realistic", "ideal"],
        format_func=lambda r: "Realistic (RTE 85%, c_deg=20)" if r == "realistic" else "Ideal (RTE 90%, c_deg=0)",
        horizontal=True,
        key="dyn_q4_regime",
    )
with qc2:
    q4_daily_strat = st.radio(
        "Daily Uplift Chart Strategy",
        options=["perfect_foresight", "d1_persistence"],
        format_func=lambda s: "PF Upper Bound" if s == "perfect_foresight" else "D-1 Persistence Lower Bound",
        horizontal=True,
        key="dyn_q4_daily_strat",
    )

q_sum = q4_df[(q4_df["granularity"] == "quarterly_summary") & (q4_df["regime"] == q4_regime)].set_index("strategy")
pf_q = q_sum.loc["perfect_foresight"]
d1_q = q_sum.loc["d1_persistence"]

qm1, qm2, qm3, qm4 = st.columns(4)
with qm1:
    st.metric(
        "PF Upper Bound (92d)",
        f"{float(pf_q['uplift_eur_mw']):+,.0f} EUR/MW",
        delta=f"{float(pf_q['uplift_pct']):+.2f}% vs 60m",
        delta_color="normal",
        help=f"15m={float(pf_q['rev_15m_eur_mw']):,.0f} vs 60m={float(pf_q['rev_60m_eur_mw']):,.0f} EUR/MW.",
    )
with qm2:
    st.metric(
        "D-1 Lower Bound (92d)",
        f"{float(d1_q['uplift_eur_mw']):+,.0f} EUR/MW",
        delta=f"{float(d1_q['uplift_pct']):+.2f}% vs 60m",
        delta_color="normal",
        help=f"15m={float(d1_q['rev_15m_eur_mw']):,.0f} vs 60m={float(d1_q['rev_60m_eur_mw']):,.0f} EUR/MW.",
    )
with qm3:
    nd91 = {
        (r["strategy"], r["regime"]): r
        for r in kpis["q4_15m_uplift"]["non_dst_91d_summary"]
    }
    pf91 = nd91[("perfect_foresight", q4_regime)]
    st.metric(
        "PF 91d Non-DST Check",
        f"{float(pf91['uplift_eur_mw']):+,.0f} EUR/MW",
        delta=f"{float(pf91['uplift_pct']):+.2f}% (excl. Oct 26)",
        delta_color="normal",
    )
with qm4:
    d1_91 = nd91[("d1_persistence", q4_regime)]
    st.metric(
        "D-1 91d Non-DST Check",
        f"{float(d1_91['uplift_eur_mw']):+,.0f} EUR/MW",
        delta=f"{float(d1_91['uplift_pct']):+.2f}% (excl. Oct 26)",
        delta_color="normal",
    )

col_q_m, col_q_d = st.columns([1.0, 1.35])
with col_q_m:
    q_mon = q4_df[(q4_df["granularity"] == "monthly") & (q4_df["regime"] == q4_regime)]
    months_q = ["2025-10", "2025-11", "2025-12"]
    fig_qm = go.Figure()
    for strat, color in [("perfect_foresight", NAVY), ("d1_persistence", ORANGE)]:
        sub = q_mon[q_mon["strategy"] == strat].set_index("period").reindex(months_q)
        fig_qm.add_trace(
            go.Bar(
                x=["Oct 2025", "Nov 2025", "Dec 2025"],
                y=sub["uplift_eur_mw"],
                name=escape_plotly_text(STRATEGY_LABELS[strat]),
                marker_color=color,
                text=[f"{v:+.0f}" for v in sub["uplift_eur_mw"]],
                textposition="outside",
                textfont={"size": 10, "color": TEXT_DARK},
                hovertemplate="%{x}: %{y:+,.1f} EUR/MW<extra></extra>",
            )
        )
    fig_qm.update_layout(barmode="group")
    apply_plotly_theme(
        fig_qm,
        title="Monthly Q4 15m − 60m Uplift (Both Bounds, EUR/MW)",
        height=345,
        top_margin=88,
        left_margin=58,
        right_margin=18,
    )
    fig_qm.add_hline(y=0, line_width=1, line_color="#9CA3AF")
    q_min = float(q_mon["uplift_eur_mw"].min())
    q_max = float(q_mon["uplift_eur_mw"].max())
    fig_qm.update_yaxes(
        title_text="Uplift (EUR/MW)",
        range=[min(q_min - 180.0, -100.0), max(q_max * 1.18, 200.0)],
    )
    st.plotly_chart(fig_qm, width="stretch", theme=None)

with col_q_d:
    q_day = q4_df[
        (q4_df["granularity"] == "daily")
        & (q4_df["regime"] == q4_regime)
        & (q4_df["strategy"] == q4_daily_strat)
    ].sort_values("period")
    nonpos_n = int(q_day["rev_60m_nonpositive"].sum())
    total_nonpos = int(kpis["q4_15m_uplift"]["daily_rev_60m_nonpositive_count"])
    bar_colors = [NAVY if float(v) >= 0 else VERMILION for v in q_day["uplift_eur_mw"]]
    fig_qd = go.Figure(
        data=go.Bar(
            x=pd.to_datetime(q_day["period"]),
            y=q_day["uplift_eur_mw"],
            marker_color=bar_colors,
            name="Daily Uplift (EUR/MW)",
            hovertemplate="%{x|%Y-%m-%d}: %{y:+,.1f} EUR/MW<extra></extra>",
        )
    )
    apply_plotly_theme(
        fig_qd,
        title=f"Daily 15m − 60m Uplift in EUR/MW ({STRATEGY_LABELS[q4_daily_strat]}, 92d)",
        height=345,
        top_margin=72,
        left_margin=58,
        right_margin=18,
        show_horizontal_legend=False,
    )
    fig_qd.add_hline(y=0, line_width=1, line_color="#9CA3AF")
    fig_qd.update_yaxes(title_text="Uplift (EUR/MW/day)")
    st.plotly_chart(fig_qd, width="stretch", theme=None)

st.caption(
    f"Daily view strictly reports absolute EUR/MW uplift (never %) because {nonpos_n}/92 days in this slice "
    f"({total_nonpos}/368 across all Q4 strategy×regime slices) have non-positive 60-min revenue (rev_60m_nonpositive == True)."
)

# 91-day non-DST robustness & 2025-10-26 DST fall-back audit table
dst_rows = {
    (r["strategy"], r["regime"]): r for r in kpis["q4_15m_uplift"]["dst_2025_10_26_rows"]
}
robust_records = []
for row in kpis["q4_15m_uplift"]["non_dst_91d_summary"]:
    key = (row["strategy"], row["regime"])
    full_row = q4_df[
        (q4_df["granularity"] == "quarterly_summary")
        & (q4_df["strategy"] == row["strategy"])
        & (q4_df["regime"] == row["regime"])
    ].iloc[0]
    dst_r = dst_rows[key]
    robust_records.append(
        {
            "Strategy": STRATEGY_LABELS[row["strategy"]],
            "Regime": row["regime"],
            "92d Uplift (EUR/MW)": f"{float(full_row['uplift_eur_mw']):+,.2f}",
            "92d Uplift %": f"{float(full_row['uplift_pct']):+.2f}%",
            "91d Non-DST (EUR/MW)": f"{float(row['uplift_eur_mw']):+,.2f}",
            "91d Non-DST %": f"{float(row['uplift_pct']):+.2f}%",
            "Oct 26 DST (100 vs 24)": f"{float(dst_r['uplift_eur_mw']):+,.2f} EUR",
        }
    )
render_html_table(pd.DataFrame(robust_records), alignments=["left", "center", "right", "right", "right", "right", "right"])

# ---------------------------------------------------------------------------
# Section 3: Cycling Degradation Frontier (c_deg x max_daily_cycles, 12 cells)
# ---------------------------------------------------------------------------
render_section_heading("Revenue vs Cycling Degradation Frontier (12 Exact Cells, RTE = 85%)")

validate_session_choice(
    "dyn_frontier_strat",
    ["ens_ewa", "perfect_foresight", "stochastic_ewa", "lear_long", "rule_quantile"],
    "ens_ewa",
)
fr_strat = st.selectbox(
    "Heatmap Strategy (12-cell c_deg × max_daily_cycles grid)",
    options=["ens_ewa", "perfect_foresight", "stochastic_ewa", "lear_long", "rule_quantile"],
    format_func=lambda s: STRATEGY_LABELS[s],
    key="dyn_frontier_strat",
)

col_fc, col_fh = st.columns([1.25, 1.0])
with col_fc:
    fig_fr = go.Figure()
    for c_deg, color in [(0.0, ORANGE), (10.0, SKY), (20.0, NAVY), (30.0, VERMILION)]:
        ens_c = fr_df[
            (fr_df["strategy"] == "ens_ewa") & np.isclose(fr_df["c_deg_eur_mwh"], c_deg, atol=1e-9)
        ].sort_values("max_daily_cycles")
        pf_c = fr_df[
            (fr_df["strategy"] == "perfect_foresight") & np.isclose(fr_df["c_deg_eur_mwh"], c_deg, atol=1e-9)
        ].sort_values("max_daily_cycles")
        fig_fr.add_trace(
            go.Scatter(
                x=pf_c["efc"],
                y=pf_c["net_revenue_eur_mw_yr"],
                mode="lines+markers",
                line={"color": color, "width": 1.6, "dash": "dot"},
                marker={"size": 7, "symbol": "diamond-open"},
                name=f"PF c={c_deg:.0f}",
                hovertemplate=f"PF c_deg={c_deg:.0f} | cap=%{{customdata:.1f}}<br>EFC: %{{x:.1f}}, Net: %{{y:,.0f}} EUR<extra></extra>",
                customdata=pf_c["max_daily_cycles"],
            )
        )
        fig_fr.add_trace(
            go.Scatter(
                x=ens_c["efc"],
                y=ens_c["net_revenue_eur_mw_yr"],
                mode="lines+markers",
                line={"color": color, "width": 2.4},
                marker={"size": 9, "symbol": "circle"},
                name=f"EWA c={c_deg:.0f}",
                hovertemplate=f"ens_ewa c_deg={c_deg:.0f} | cap=%{{customdata:.1f}}<br>EFC: %{{x:.1f}}, Net: %{{y:,.0f}} EUR<extra></extra>",
                customdata=ens_c["max_daily_cycles"],
            )
        )
    apply_plotly_theme(
        fig_fr,
        title="Net Revenue vs Annual EFC (Solid = ens_ewa, Dotted = PF)",
        height=405,
        top_margin=112,
        left_margin=66,
        right_margin=20,
        legend_y=1.02,
        hovermode="closest",
    )
    fig_fr.update_xaxes(title_text="Annual Equivalent Full Cycles (EFC/yr)")
    fig_fr.update_yaxes(title_text="Annual Net Revenue (EUR/MW/yr)", rangemode="tozero")
    st.plotly_chart(fig_fr, width="stretch", theme=None)

with col_fh:
    sub_f = fr_df[fr_df["strategy"] == fr_strat]
    c_vals = sorted(float(x) for x in sub_f["c_deg_eur_mwh"].unique())
    k_vals = sorted(float(x) for x in sub_f["max_daily_cycles"].unique())
    rev_piv = sub_f.pivot(index="c_deg_eur_mwh", columns="max_daily_cycles", values="net_revenue_eur_mw_yr").reindex(
        index=c_vals, columns=k_vals
    )
    npc_piv = sub_f.pivot(index="c_deg_eur_mwh", columns="max_daily_cycles", values="net_per_cycle_eur").reindex(
        index=c_vals, columns=k_vals
    )
    z_min = float(rev_piv.to_numpy().min())
    z_max = float(rev_piv.to_numpy().max())

    fig_fh = go.Figure(
        data=go.Heatmap(
            z=rev_piv.to_numpy(dtype=float),
            x=[f"{k:.1f} cyc/d" for k in k_vals],
            y=[f"{c:.0f} EUR/MWh" for c in c_vals],
            colorscale=[[0.0, "#EBF3FA"], [0.5, "#5B9BD5"], [1.0, "#0F4C81"]],
            zmin=z_min,
            zmax=z_max,
            colorbar={"title": {"text": "EUR/MW/yr", "side": "right"}, "thickness": 14, "xpad": 10},
            hovertemplate="c_deg=%{y}, cap=%{x}<br>Net: %{z:,.0f} EUR/MW/yr<extra></extra>",
            xgap=3,
            ygap=3,
        )
    )
    for i, c_v in enumerate(c_vals):
        for j, k_v in enumerate(k_vals):
            val = float(rev_piv.iloc[i, j])
            npc = float(npc_piv.iloc[i, j])
            t_norm = 0.0 if z_max <= z_min else (val - z_min) / (z_max - z_min)
            if t_norm < 0.5:
                bg = lerp_hex_color("#EBF3FA", "#5B9BD5", t_norm / 0.5)
            else:
                bg = lerp_hex_color("#5B9BD5", "#0F4C81", (t_norm - 0.5) / 0.5)
            fg = contrast_text_color(bg)
            fig_fh.add_annotation(
                x=f"{k_v:.1f} cyc/d",
                y=f"{c_v:.0f} EUR/MWh",
                text=(
                    f"{escape_plotly_text(f'{val:,.0f} EUR')}<br>"
                    f"{escape_plotly_text(f'({npc:.0f}/cyc)')}"
                ),
                showarrow=False,
                font={"size": 10, "color": fg},
            )
    apply_plotly_theme(
        fig_fh,
        title=f"12-Cell Frontier Heatmap: {STRATEGY_LABELS[fr_strat]}",
        height=405,
        top_margin=64,
        left_margin=104,
        right_margin=98,
        show_horizontal_legend=False,
        hovermode="closest",
    )
    fig_fh.update_xaxes(type="category")
    fig_fh.update_yaxes(type="category", showgrid=False)
    st.plotly_chart(fig_fh, width="stretch", theme=None)

# Full 12-cell comparison table
piv_all = fr_df.pivot_table(
    index=["c_deg_eur_mwh", "max_daily_cycles"],
    columns="strategy",
    values="net_revenue_eur_mw_yr",
).reset_index()
ens_fr_indexed = fr_df[fr_df["strategy"] == "ens_ewa"].set_index(["c_deg_eur_mwh", "max_daily_cycles"])
tbl_rows = []
for r in piv_all.sort_values(["c_deg_eur_mwh", "max_daily_cycles"]).itertuples(index=False):
    key = (float(r.c_deg_eur_mwh), float(r.max_daily_cycles))
    pf_v = float(r.perfect_foresight)
    ens_v = float(r.ens_ewa)
    sto_v = float(r.stochastic_ewa)
    ens_efc = float(ens_fr_indexed.loc[key, "efc"])
    ens_npc = float(ens_fr_indexed.loc[key, "net_per_cycle_eur"]) if ens_efc > 0.0 else 0.0
    tbl_rows.append(
        {
            "c_deg (EUR/MWh)": f"{key[0]:.0f}",
            "Cap (cyc/d)": f"{key[1]:.1f}",
            "PF Net (EUR)": f"{pf_v:,.0f}",
            "ens_ewa Net (EUR)": f"{ens_v:,.0f}",
            "CVaR80 Net (EUR)": f"{sto_v:,.0f}",
            "ens_ewa Capture": f"{(ens_v / pf_v) * 100.0:.2f}%",
            "ens_ewa EFC": f"{ens_efc:.1f}",
            "ens_ewa EUR/cyc": f"{ens_npc:.1f}",
        }
    )
render_html_table(pd.DataFrame(tbl_rows), alignments=["right"] * 8)

render_footer()
