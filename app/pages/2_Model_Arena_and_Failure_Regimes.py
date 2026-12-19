"""Page 3: Model Arena & Failure Regimes."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from utils import (
    BLUE,
    MONTH_NAMES,
    NAVY,
    ORANGE,
    STRATEGY_COLORS,
    STRATEGY_LABELS,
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
    render_info_card,
    render_section_heading,
    validate_session_choice,
)

st.set_page_config(
    page_title="Model Arena & Failure Regimes | DE-LU BESS",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

kpis = load_kpis_summary()
ann_df = load_parquet("annual_performance_de.parquet")
dm_df = load_parquet("dm_matrix_de.parquet")
fm_df = load_parquet("failure_matrix_de.parquet")
ewa_df = load_parquet("ewa_weights_de.parquet")
fc_df = load_parquet("forecasts_de.parquet")

render_header(
    title="Model Arena & Failure Regimes",
    subtitle=(
        "Statistical error vs economic BESS revenue decoupling, Multivariate Diebold-Mariano significance, "
        "monthly & weather-regime failure audits, and 365-day Online EWA expert weights."
    ),
    kpis=kpis,
)

validate_session_choice("arena_regime", ["realistic", "ideal"], "realistic")
validate_session_choice("arena_dm_norm", [1, 2], 1)

c_reg, c_dm = st.columns([1.15, 1.0])
with c_reg:
    regime = st.radio(
        "Evaluation Regime",
        options=["realistic", "ideal"],
        format_func=lambda r: "Realistic (RTE 85%, c_deg=20)" if r == "realistic" else "Ideal (RTE 90%, c_deg=0)",
        horizontal=True,
        key="arena_regime",
    )
with c_dm:
    dm_norm = st.radio(
        "Multivariate DM Loss Norm",
        options=[1, 2],
        format_func=lambda n: "norm = 1 (MAE Loss)" if n == 1 else "norm = 2 (MSE Loss)",
        horizontal=True,
        key="arena_dm_norm",
    )

ann_r = ann_df[(ann_df["regime"] == regime) & (ann_df["horizon_mode"] == "rolling")].copy()
forecast_models = ["naive", "lear_vanilla", "lear_short", "lear_long", "lgbm", "ens_equal", "ens_ewa"]
fc_rows = ann_r[ann_r["strategy"].isin(forecast_models)].copy()
fc_rows["mae_rank"] = fc_rows["mae_eur_mwh"].rank(method="min").astype(int)
fc_rows["rev_rank_all"] = ann_r.loc[ann_r["strategy"] != "perfect_foresight", "net_revenue_eur_mw_yr"].rank(
    ascending=False, method="min"
).reindex(fc_rows.index).astype(int)
fc_rows = fc_rows.sort_values("mae_eur_mwh", ascending=True)

# ---------------------------------------------------------------------------
# Section 1: Statistical Error vs Economic Value Decoupling
# ---------------------------------------------------------------------------
render_section_heading("Statistical Error vs Economic Value Decoupling (2025 OOS)")

lgbm_row = fc_rows[fc_rows["strategy"] == "lgbm"].iloc[0]
lear_long_row = fc_rows[fc_rows["strategy"] == "lear_long"].iloc[0]
lear_van_row = fc_rows[fc_rows["strategy"] == "lear_vanilla"].iloc[0]
lgbm_mae = float(lgbm_row["mae_eur_mwh"])
van_mae = float(lear_van_row["mae_eur_mwh"])
long_mae = float(lear_long_row["mae_eur_mwh"])
lgbm_sp = float(lgbm_row["spread_mae_eur_mwh"])
van_sp = float(lear_van_row["spread_mae_eur_mwh"])
long_sp = float(lear_long_row["spread_mae_eur_mwh"])
lgbm_rev = float(lgbm_row["net_revenue_eur_mw_yr"])
van_rev = float(lear_van_row["net_revenue_eur_mw_yr"])
long_rev = float(lear_long_row["net_revenue_eur_mw_yr"])

mae_cmp_word = "worse than" if (lgbm_mae > van_mae and lgbm_mae > long_mae) else "compared with"
sp_cmp_word = "beats both linear models on" if (lgbm_sp < van_sp and lgbm_sp < long_sp) else "posts"
rev_cmp_word = "ahead of both linear models" if (lgbm_rev > van_rev and lgbm_rev > long_rev) else "vs linear models"

n_non_oracle = int((ann_r["strategy"] != "perfect_foresight").sum())
render_info_card(
    title="Why Lower Point MAE Does Not Guarantee Higher BESS Revenue",
    body_lines=[
        (
            f"In the {regime} regime, lgbm ranks #{int(lgbm_row['mae_rank'])}/7 on hourly MAE "
            f"({lgbm_mae:.2f} EUR/MWh) — {mae_cmp_word} lear_vanilla ({van_mae:.2f}) and lear_long ({long_mae:.2f}) "
            f"— yet {sp_cmp_word} daily Spread MAE ({lgbm_sp:.2f} vs {van_sp:.2f} / {long_sp:.2f} EUR/MWh) "
            f"and achieves #{int(lgbm_row['rev_rank_all'])}/{n_non_oracle} non-oracle net revenue "
            f"({lgbm_rev:,.0f} EUR/MW/yr, {float(lgbm_row['capture_rate_vs_pf']) * 100:.2f}% capture, "
            f"{rev_cmp_word}: {van_rev:,.0f} / {long_rev:,.0f} EUR/MW/yr)."
        ),
        "Storage arbitrage monetizes peak-to-trough price ordering and spreads, not uniform hourly L1 accuracy.",
    ],
    accent=ORANGE,
    badge="MAE vs Revenue Decoupling",
    badge_bg="#FEF3C7",
    badge_fg="#9A5B00",
)

col_stat, col_econ = st.columns(2)
with col_stat:
    fc_plot = fc_rows.sort_values("mae_eur_mwh", ascending=True)
    fig_stat = go.Figure()
    fig_stat.add_trace(
        go.Bar(
            x=[STRATEGY_LABELS[s].split(" (")[0] for s in fc_plot["strategy"]],
            y=fc_plot["mae_eur_mwh"],
            name="Hourly MAE (EUR/MWh)",
            marker_color=NAVY,
            hovertemplate="%{x} MAE: %{y:.2f} EUR/MWh<extra></extra>",
        )
    )
    fig_stat.add_trace(
        go.Bar(
            x=[STRATEGY_LABELS[s].split(" (")[0] for s in fc_plot["strategy"]],
            y=fc_plot["spread_mae_eur_mwh"],
            name="Daily Spread MAE (EUR/MWh)",
            marker_color=ORANGE,
            hovertemplate="%{x} Spread MAE: %{y:.2f} EUR/MWh<extra></extra>",
        )
    )
    fig_stat.update_layout(barmode="group")
    apply_plotly_theme(
        fig_stat,
        title="Statistical Forecast Error (Lower = Better)",
        height=370,
        top_margin=88,
        bottom_margin=64,
        legend_y=1.03,
    )
    fig_stat.update_yaxes(title_text="Error (EUR/MWh)", rangemode="tozero")
    st.plotly_chart(fig_stat, width="stretch", theme=None)

with col_econ:
    econ_plot = ann_r.sort_values("net_revenue_eur_mw_yr", ascending=False)
    fig_econ = go.Figure()
    fig_econ.add_trace(
        go.Bar(
            x=[STRATEGY_LABELS[s].split(" (")[0] for s in econ_plot["strategy"]],
            y=econ_plot["net_revenue_eur_mw_yr"],
            marker_color=[STRATEGY_COLORS[s] for s in econ_plot["strategy"]],
            text=[f"{v * 100:.1f}%" for v in econ_plot["capture_rate_vs_pf"]],
            textposition="outside",
            textfont={"size": 10, "color": TEXT_DARK},
            name="Net Revenue",
            hovertemplate="%{x}: %{y:,.0f} EUR/MW/yr (%{text} capture)<extra></extra>",
        )
    )
    max_rev = float(econ_plot["net_revenue_eur_mw_yr"].max())
    apply_plotly_theme(
        fig_econ,
        title="Economic Value & PF Capture % (Higher = Better)",
        height=370,
        top_margin=82,
        bottom_margin=64,
        show_horizontal_legend=False,
    )
    fig_econ.update_yaxes(title_text="Net Revenue (EUR/MW/yr)", range=[0, max_rev * 1.24])
    fig_econ.update_xaxes(tickangle=-25)
    st.plotly_chart(fig_econ, width="stretch", theme=None)

# Full arena table
table_order = ann_r.sort_values("net_revenue_eur_mw_yr", ascending=False).copy()
arena_tbl = pd.DataFrame(
    {
        "Strategy": [STRATEGY_LABELS[s] for s in table_order["strategy"]],
        "Net Rev (EUR/MW/yr)": [f"{v:,.0f}" for v in table_order["net_revenue_eur_mw_yr"]],
        "Capture %": [f"{v * 100:.2f}%" for v in table_order["capture_rate_vs_pf"]],
        "EFC": [f"{v:.1f}" for v in table_order["efc"]],
        "MAE": ["—" if s in ("perfect_foresight", "rule_quantile") else f"{v:.2f}" for s, v in zip(table_order["strategy"], table_order["mae_eur_mwh"])],
        "rMAE": ["—" if s in ("perfect_foresight", "rule_quantile") else f"{v:.3f}" for s, v in zip(table_order["strategy"], table_order["rmae"])],
        "Spread MAE": ["—" if s in ("perfect_foresight", "rule_quantile") else f"{v:.2f}" for s, v in zip(table_order["strategy"], table_order["spread_mae_eur_mwh"])],
        "Pinball Band": [
            f"{v:.2f}" if has_b else "—"
            for v, has_b in zip(table_order["pinball_band_eur_mwh"], table_order["has_probabilistic_band"])
        ],
    }
)
render_html_table(arena_tbl, alignments=["left"] + ["right"] * 7)

# Dynamic sMAPE distortion caveat computed directly from forecasts_de.parquet
y_true = fc_df["price_da_eur_mwh"].to_numpy()
y_hat = fc_df["ens_ewa"].to_numpy()
denom = np.abs(y_true) + np.abs(y_hat)
smape_hr = np.where(denom > 1e-12, 200.0 * np.abs(y_true - y_hat) / denom, 0.0)
smape_all = float(np.mean(smape_hr))
smape_pos20 = float(np.mean(smape_hr[y_true >= 20.0]))
smape_neg = float(np.mean(smape_hr[y_true < 0.0]))
n_neg = int(np.sum(y_true < 0.0))
st.caption(
    f"Metric caveat — sMAPE breaks down around zero/negative DE-LU prices: ens_ewa 2025 sMAPE is "
    f"{smape_all:.1f}% overall, {smape_pos20:.1f}% on hours >= 20 EUR/MWh, and {smape_neg:.1f}% on "
    f"{n_neg} negative-price hours. This workbench ranks models on MAE, rMAE, Spread MAE, Pinball, and Net Revenue."
)

# ---------------------------------------------------------------------------
# Section 2: Multivariate Diebold-Mariano One-Sided p-Value Heatmap
# ---------------------------------------------------------------------------
render_section_heading(f"Multivariate Diebold-Mariano Test Matrix (norm = {dm_norm}, N = 365 days)")

dm_sub = dm_df[dm_df["norm"] == dm_norm]
dm_piv = dm_sub.pivot(index="model_row", columns="model_col", values="p_value").reindex(
    index=forecast_models, columns=forecast_models
)
stat_piv = dm_sub.pivot(index="model_row", columns="model_col", values="dm_stat").reindex(
    index=forecast_models, columns=forecast_models
)

# Color mapping: dark navy (#0F4C81) for strong significance p<=0.001, steel blue around 0.05, light gray for p>=0.20
def _dm_bg_color(p: float) -> str:
    if p <= 0.01:
        return lerp_hex_color("#0F4C81", "#1E669E", p / 0.01)
    if p <= 0.05:
        return lerp_hex_color("#1E669E", "#6CAAD6", (p - 0.01) / 0.04)
    if p <= 0.25:
        return lerp_hex_color("#6CAAD6", "#E5E7EB", (p - 0.05) / 0.20)
    return "#F3F4F6"

dm_colorscale = [
    [0.0, "#0F4C81"],
    [0.04, "#1E669E"],
    [0.20, "#6CAAD6"],
    [0.80, "#E5E7EB"],
    [1.0, "#F3F4F6"],
]
z_dm = np.clip(dm_piv.to_numpy(dtype=float), 0.0, 0.25)

fig_dm = go.Figure(
    data=go.Heatmap(
        z=z_dm,
        x=[m.replace("_", "<br>") for m in forecast_models],
        y=[m for m in forecast_models],
        colorscale=dm_colorscale,
        zmin=0.0,
        zmax=0.25,
        colorbar={
            "title": {"text": "p-value (capped 0.25)", "side": "right"},
            "tickvals": [0.0, 0.05, 0.10, 0.20, 0.25],
            "ticktext": ["0.00", "0.05", "0.10", "0.20", ">=0.25"],
            "thickness": 16,
            "xpad": 12,
        },
        customdata=np.dstack([dm_piv.to_numpy(dtype=float), stat_piv.to_numpy(dtype=float)]),
        hovertemplate="Row %{y} vs Col %{x}<br>p-value = %{customdata[0]:.4g}<br>DM stat = %{customdata[1]:.2f}<extra></extra>",
        xgap=2,
        ygap=2,
    )
)
for i, row_m in enumerate(forecast_models):
    for j, col_m in enumerate(forecast_models):
        pv = float(dm_piv.iloc[i, j])
        bg = _dm_bg_color(pv)
        fg = contrast_text_color(bg)
        txt = "—" if i == j else ("<0.001" if pv < 0.001 else f"{pv:.3f}")
        fig_dm.add_annotation(
            x=col_m.replace("_", "<br>"),
            y=row_m,
            text=escape_plotly_text(txt),
            showarrow=False,
            font={"size": 11, "color": fg, "family": "Inter, sans-serif"},
        )

apply_plotly_theme(
    fig_dm,
    title=f"One-Sided Multivariate DM p-Values (H1: Column Model Beats Row Model, norm={dm_norm})",
    height=390,
    top_margin=64,
    bottom_margin=58,
    left_margin=108,
    right_margin=106,
    show_horizontal_legend=False,
    hovermode="closest",
)
fig_dm.update_yaxes(autorange="reversed", showgrid=False)
st.plotly_chart(fig_dm, width="stretch", theme=None)

# ---------------------------------------------------------------------------
# Section 3: Monthly & Physical Weather Regime Failure Matrix Heatmaps
# ---------------------------------------------------------------------------
render_section_heading("Monthly & Physical Weather Regime Failure Matrix")

strat_order_fm = [
    "ens_ewa",
    "ens_equal",
    "stochastic_ewa",
    "lgbm",
    "lear_vanilla",
    "lear_long",
    "lear_short",
    "naive",
    "rule_quantile",
]

def _capture_bg_color(cap_pct: float) -> str:
    # Diverging accessible palette: vermilion below 65%, pale amber 65-85%, navy/teal >= 90%
    if cap_pct < 65.0:
        return lerp_hex_color("#B43C00", "#F3A683", cap_pct / 65.0)
    if cap_pct < 85.0:
        return lerp_hex_color("#FDE68A", "#E6F6F1", (cap_pct - 65.0) / 20.0)
    return lerp_hex_color("#7BC8B2", "#0F4C81", (cap_pct - 85.0) / 15.0)

def _build_failure_heatmap(slice_type: str, col_order: list[str], title: str, height: int = 380) -> go.Figure:
    sub = fm_df[(fm_df["regime"] == regime) & (fm_df["slice_type"] == slice_type) & (fm_df["strategy"].isin(strat_order_fm))]
    cap_piv = (
        sub.pivot(index="strategy", columns="slice_value", values="capture_rate_vs_pf")
        .reindex(index=strat_order_fm, columns=col_order)
        * 100.0
    )
    fail_piv = sub.pivot(index="strategy", columns="slice_value", values="is_failure").reindex(
        index=strat_order_fm, columns=col_order
    )
    net_piv = sub.pivot(index="strategy", columns="slice_value", values="net_eur").reindex(
        index=strat_order_fm, columns=col_order
    )

    colorscale = [
        [0.0, "#B43C00"],
        [0.50, "#F3A683"],
        [0.65, "#FDE68A"],
        [0.85, "#E6F6F1"],
        [0.92, "#7BC8B2"],
        [1.0, "#0F4C81"],
    ]
    z = np.clip(cap_piv.to_numpy(dtype=float), 0.0, 100.0)
    fig_h = go.Figure(
        data=go.Heatmap(
            z=z,
            x=col_order,
            y=strat_order_fm,
            colorscale=colorscale,
            zmin=0.0,
            zmax=100.0,
            colorbar={"title": {"text": "Capture %", "side": "right"}, "thickness": 14, "xpad": 10},
            customdata=np.dstack([cap_piv.to_numpy(dtype=float), net_piv.to_numpy(dtype=float)]),
            hovertemplate="%{y} | %{x}<br>Capture: %{customdata[0]:.1f}%<br>Net: %{customdata[1]:,.0f} EUR/MW<extra></extra>",
            xgap=2,
            ygap=2,
        )
    )
    for i, s_name in enumerate(strat_order_fm):
        for j, c_name in enumerate(col_order):
            val = float(cap_piv.iloc[i, j])
            is_fail = bool(fail_piv.iloc[i, j])
            fg = contrast_text_color(_capture_bg_color(val))
            label = f"{val:.0f}%!" if is_fail else f"{val:.0f}%"
            fig_h.add_annotation(
                x=c_name,
                y=s_name,
                text=escape_plotly_text(label),
                showarrow=False,
                font={"size": 9 if len(col_order) > 6 else 11, "color": fg},
            )
    apply_plotly_theme(
        fig_h,
        title=title,
        height=height,
        top_margin=58,
        bottom_margin=50,
        left_margin=108,
        right_margin=92,
        show_horizontal_legend=False,
        hovermode="closest",
    )
    fig_h.update_yaxes(autorange="reversed", showgrid=False)
    return fig_h

col_fm1, col_fm2 = st.columns([1.45, 1.0])
with col_fm1:
    st.plotly_chart(
        _build_failure_heatmap(
            "monthly",
            MONTH_NAMES,
            "Monthly Capture Rate vs PF ('!' = Failure Flag)",
            height=385,
        ),
        width="stretch",
        theme=None,
    )
with col_fm2:
    weather_cols = ["PV Deep Negative", "Winter Dunkelflaute Spike", "Normal Low-Vol"]
    st.plotly_chart(
        _build_failure_heatmap(
            "weather_regime",
            weather_cols,
            "Physical Weather Regime Capture ('!' = Failure)",
            height=385,
        ),
        width="stretch",
        theme=None,
    )

st.caption(
    "Failure flag ('!'): capture rate < 65% of PF OR net revenue below heuristic rule_quantile in the slice. "
    f"2025 day counts: PV Deep Negative = {kpis['weather_regime_days_2025']['PV Deep Negative']} d, "
    f"Winter Dunkelflaute Spike = {kpis['weather_regime_days_2025']['Winter Dunkelflaute Spike']} d, "
    f"Normal Low-Vol = {kpis['weather_regime_days_2025']['Normal Low-Vol']} d."
)

# ---------------------------------------------------------------------------
# Section 4: Online EWA 365-Day Expert Weight Evolution & Confidence Score
# ---------------------------------------------------------------------------
render_section_heading("Online EWA 365-Day Expert Weights & Causal Confidence")

ewa_plot = ewa_df.copy()
ewa_plot["dt"] = pd.to_datetime(ewa_plot["date"])
min_conf_row = ewa_plot.sort_values("confidence_score", ascending=True).iloc[0]

fig_ewa = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.11,
    row_heights=[0.54, 0.46],
    specs=[[{"secondary_y": False}], [{"secondary_y": True}]],
    subplot_titles=(
        "Online EWA Expert Weights (30d Window, eta=0.2, Shrinkage=0.15 — Zero Weight Collapse)",
        "Daily Causal Confidence Score (0–100) vs Expert Disagreement Std (EUR/MWh)",
    ),
)
fig_ewa.add_trace(
    go.Scatter(
        x=ewa_plot["dt"],
        y=ewa_plot["w_lear_short"] * 100.0,
        mode="lines",
        stackgroup="w",
        line={"width": 0.6, "color": "#7A6A9B"},
        fillcolor="rgba(122, 106, 155, 0.72)",
        name="lear_short (84d)",
        hovertemplate="%{y:.1f}%<extra></extra>",
    ),
    row=1,
    col=1,
)
fig_ewa.add_trace(
    go.Scatter(
        x=ewa_plot["dt"],
        y=ewa_plot["w_lear_long"] * 100.0,
        mode="lines",
        stackgroup="w",
        line={"width": 0.6, "color": BLUE},
        fillcolor="rgba(0, 114, 178, 0.74)",
        name="lear_long (721d)",
        hovertemplate="%{y:.1f}%<extra></extra>",
    ),
    row=1,
    col=1,
)
fig_ewa.add_trace(
    go.Scatter(
        x=ewa_plot["dt"],
        y=ewa_plot["w_lgbm"] * 100.0,
        mode="lines",
        stackgroup="w",
        line={"width": 0.6, "color": ORANGE},
        fillcolor="rgba(230, 159, 0, 0.75)",
        name="lgbm (Split)",
        hovertemplate="%{y:.1f}%<extra></extra>",
    ),
    row=1,
    col=1,
)
fig_ewa.add_trace(
    go.Scatter(
        x=ewa_plot["dt"],
        y=ewa_plot["confidence_score"],
        mode="lines",
        line={"color": NAVY, "width": 1.9},
        name="Confidence (0–100)",
        hovertemplate="%{y:.1f}/100<extra></extra>",
    ),
    row=2,
    col=1,
    secondary_y=False,
)
fig_ewa.add_trace(
    go.Bar(
        x=ewa_plot["dt"],
        y=ewa_plot["expert_std_mean_eur_mwh"],
        marker_color="rgba(213, 94, 0, 0.42)",
        name="Expert Std (EUR/MWh)",
        hovertemplate="%{y:.1f} EUR/MWh<extra></extra>",
    ),
    row=2,
    col=1,
    secondary_y=True,
)
fig_ewa.add_annotation(
    x=min_conf_row["dt"],
    y=float(min_conf_row["confidence_score"]),
    xref="x2",
    yref="y2",
    text=escape_plotly_text(f"Min: {min_conf_row['date']} ({float(min_conf_row['confidence_score']):.1f})"),
    showarrow=True,
    arrowhead=2,
    ax=-55,
    ay=24,
    font={"size": 11, "color": VERMILION},
    arrowcolor=VERMILION,
    bgcolor="#FFFFFF",
    bordercolor=VERMILION,
)

apply_plotly_theme(
    fig_ewa,
    title=None,
    height=535,
    top_margin=86,
    bottom_margin=46,
    left_margin=60,
    right_margin=60,
    legend_y=1.058,
)
for ann in fig_ewa.layout.annotations:
    if ann.text and "Min:" not in str(ann.text):
        ann.font = {"size": 12, "color": NAVY}
fig_ewa.update_yaxes(title_text="Weight (%)", range=[0, 100], row=1, col=1)
fig_ewa.update_yaxes(title_text="Score (0–100)", range=[20, 80], row=2, col=1, secondary_y=False)
fig_ewa.update_yaxes(title_text="Std (EUR/MWh)", range=[0, 70], showgrid=False, row=2, col=1, secondary_y=True)
st.plotly_chart(fig_ewa, width="stretch", theme=None)

st.caption(
    f"Weight bounds in 2025: lear_short [{float(ewa_df['w_lear_short'].min()):.1%}, {float(ewa_df['w_lear_short'].max()):.1%}], "
    f"lear_long [{float(ewa_df['w_lear_long'].min()):.1%}, {float(ewa_df['w_lear_long'].max()):.1%}], "
    f"lgbm [{float(ewa_df['w_lgbm'].min()):.1%}, {float(ewa_df['w_lgbm'].max()):.1%}]. "
    f"Mean causal confidence = {float(ewa_df['confidence_score'].mean()):.1f}/100."
)

render_footer()
