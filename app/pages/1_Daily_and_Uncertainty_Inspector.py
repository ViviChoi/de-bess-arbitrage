"""Page 2: Daily & Uncertainty Inspector."""

from __future__ import annotations

from datetime import date

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from utils import (
    BLUE,
    NAVY,
    ORANGE,
    PURPLE,
    SKY,
    SLATE,
    TEAL,
    VERMILION,
    apply_plotly_theme,
    escape_plotly_text,
    load_kpis_summary,
    load_parquet,
    load_trader_postmortems,
    render_footer,
    render_header,
    render_html_table,
    render_section_heading,
    resolve_extreme_day_presets,
    validate_session_choice,
    validate_session_date,
)

st.set_page_config(
    page_title="Daily & Uncertainty Inspector | DE-LU BESS",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

kpis = load_kpis_summary()
postmortems = load_trader_postmortems()
daily_df = load_parquet("daily_dispatch_2025_de.parquet")
hourly_df = load_parquet("hourly_dispatch_2025_de.parquet")
panel_df = load_parquet("panel_de.parquet")
ewa_df = load_parquet("ewa_weights_de.parquet")

render_header(
    title="Daily & Uncertainty Inspector",
    subtitle=(
        "Synchronized hourly DA prices, causal [P10, P90] forecast uncertainty bands, "
        "deterministic vs CVaR80 stochastic dispatch & SOC, and German renewable/load fundamentals."
    ),
    kpis=kpis,
)

presets = resolve_extreme_day_presets(postmortems, daily_df)
min_d = date(2025, 1, 1)
max_d = date(2025, 12, 31)
default_d = date.fromisoformat(presets[0]["date"])

validate_session_date("inspector_date", min_d, max_d, default_d)
validate_session_choice("inspector_regime", ["realistic", "ideal"], "realistic")


def _select_preset_date(iso_date: str) -> None:
    st.session_state["inspector_date"] = date.fromisoformat(iso_date)


# Controls row: date picker + regime toggle
ctrl_l, ctrl_r = st.columns([1.0, 1.3])
with ctrl_l:
    selected_date = st.date_input(
        "Inspect 2025 Delivery Date",
        min_value=min_d,
        max_value=max_d,
        key="inspector_date",
    )
with ctrl_r:
    regime = st.radio(
        "Dispatch Regime",
        options=["realistic", "ideal"],
        format_func=lambda r: "Realistic (RTE 85%, c_deg=20)" if r == "realistic" else "Ideal (RTE 90%, c_deg=0)",
        horizontal=True,
        key="inspector_regime",
    )

# 4 compact extreme-day preset buttons (short labels so zero ellipsis)
st.markdown(
    '<div style="font-size:0.80rem;font-weight:600;color:#4B5563;margin:0.2rem 0 0.3rem 0;">'
    "Extreme-Day Presets (resolved dynamically from 2025 data):</div>",
    unsafe_allow_html=True,
)
pcols = st.columns(4)
for col, preset in zip(pcols, presets):
    with col:
        st.button(
            preset["label"],
            key=f"preset_{preset['key']}",
            help=preset["hint"],
            width="stretch",
            on_click=_select_preset_date,
            args=(preset["date"],),
        )

date_str = selected_date.isoformat()
active_hint = " · ".join(f"{p['label']}={p['date']}" for p in presets)
st.caption(f"Preset dates: {active_hint} (Dunkelflaute shows next-highest spike distinct from Best Day).")

# Filter day slices
d_slice = daily_df[
    (daily_df["date"] == date_str)
    & (daily_df["regime"] == regime)
    & (daily_df["horizon_mode"] == "rolling")
].set_index("strategy")

h_ens = hourly_df[
    (hourly_df["date"] == date_str)
    & (hourly_df["regime"] == regime)
    & (hourly_df["strategy"] == "ens_ewa")
].sort_values("hour")
h_sto = hourly_df[
    (hourly_df["date"] == date_str)
    & (hourly_df["regime"] == regime)
    & (hourly_df["strategy"] == "stochastic_ewa")
].sort_values("hour")
p_day = panel_df[panel_df["date"] == date_str].sort_values("hour")
ewa_day = ewa_df[ewa_df["date"] == date_str]
annual_conf_mean = float(ewa_df["confidence_score"].mean())

ens_row = d_slice.loc["ens_ewa"]
sto_row = d_slice.loc["stochastic_ewa"]
pf_matched_net = float(ens_row["pf_matched_net_profit_eur"])
ens_net = float(ens_row["net_profit_eur"])
sto_net = float(sto_row["net_profit_eur"])
conf_score = float(ens_row["confidence_score"])

# Daily KPI strip
m1, m2, m3, m4, m5 = st.columns(5)
with m1:
    st.metric(
        "DA Price Spread",
        f"{float(ens_row['price_spread_eur_mwh']):,.1f} EUR",
        delta=f"{int(ens_row['neg_price_hours'])} neg h · {str(ens_row['weather_regime']).split()[0]}",
        delta_color="off",
        help=f"Min {float(ens_row['price_min_eur_mwh']):,.2f} to Max {float(ens_row['price_max_eur_mwh']):,.2f} EUR/MWh.",
    )
with m2:
    st.metric(
        "ens_ewa Net Cash",
        f"{ens_net:,.1f} EUR",
        delta=f"{float(ens_row['efc']):.2f} EFC",
        delta_color="off",
        help=f"Total value incl. terminal SOC delta: {float(ens_row['total_value_eur']):,.1f} EUR/MW.",
    )
with m3:
    st.metric(
        "CVaR80 Net Cash",
        f"{sto_net:,.1f} EUR",
        delta=f"{sto_net - ens_net:+.1f} vs ens_ewa",
        delta_color="normal",
        help=(
            f"stochastic_ewa total value incl. terminal SOC delta: {float(sto_row['total_value_eur']):,.1f} EUR/MW "
            f"({float(sto_row['efc']):.2f} EFC)."
        ),
    )
with m4:
    st.metric(
        "PF Matched-SOC Cash",
        f"{pf_matched_net:,.1f} EUR",
        delta=f"{ens_net - pf_matched_net:+.1f} EUR gap",
        delta_color="normal",
        help=f"ens_ewa shortfall vs matched-SOC PF total value: {float(ens_row['pf_matched_total_value_eur']) - float(ens_row['total_value_eur']):,.1f} EUR.",
    )
with m5:
    st.metric(
        "Causal Confidence",
        f"{conf_score:.1f} / 100",
        delta=f"{conf_score - annual_conf_mean:+.1f} vs avg",
        delta_color="normal",
        help="Strictly causal D-1 confidence index combining expert disagreement and [P10, P90] width.",
    )

# ---------------------------------------------------------------------------
# Synchronized 3-row Plotly chart
# ---------------------------------------------------------------------------
render_section_heading(f"Hourly Price, Dispatch & Fundamentals — {date_str}")

hours = h_ens["hour"].to_numpy()
fig = make_subplots(
    rows=3,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.09,
    row_heights=[0.38, 0.34, 0.28],
    specs=[
        [{"secondary_y": False}],
        [{"secondary_y": True}],
        [{"secondary_y": False}],
    ],
    subplot_titles=(
        escape_plotly_text(
            f"DA Price vs ens_ewa Forecast & Causal [P10, P90] Band ({ens_row['weather_regime']})"
        ),
        "Hourly Dispatch (+Discharge / -Charge MW) & SOC Trajectory (%)",
        "German Renewable Supply Forecast (Stacked) vs Load Forecast (MW)",
    ),
)

# Row 1: [P10, P90] band + Realized DA + ens_ewa Forecast
fig.add_trace(
    go.Scatter(
        x=hours,
        y=h_ens["p90_eur_mwh"],
        mode="lines",
        line={"width": 0},
        showlegend=False,
        hoverinfo="skip",
    ),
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
        fillcolor="rgba(86, 180, 233, 0.24)",
        name="ens_ewa [P10, P90]",
        hovertemplate="P10: %{y:,.1f} EUR/MWh<extra></extra>",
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
        line={"color": SLATE, "width": 2.3},
        name="Realized DA",
        hovertemplate="%{y:,.2f} EUR/MWh<extra></extra>",
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=hours,
        y=h_ens["forecast_price_eur_mwh"],
        mode="lines",
        line={"color": NAVY, "width": 2.2, "dash": "dash"},
        name="ens_ewa Forecast",
        hovertemplate="%{y:,.2f} EUR/MWh<extra></extra>",
    ),
    row=1,
    col=1,
)
fig.add_hline(y=0, line_width=1, line_dash="dot", line_color="#9CA3AF", row=1, col=1)

# Row 2: Signed dispatch (+dis / -ch) + SOC% on secondary y-axis
ens_signed = h_ens["p_dis_mw"] - h_ens["p_ch_mw"]
sto_signed = h_sto["p_dis_mw"] - h_sto["p_ch_mw"]
fig.add_trace(
    go.Bar(
        x=hours,
        y=ens_signed,
        name="ens_ewa Dispatch",
        marker_color=NAVY,
        opacity=0.88,
        hovertemplate="%{y:+.2f} MW<extra></extra>",
    ),
    row=2,
    col=1,
    secondary_y=False,
)
fig.add_trace(
    go.Bar(
        x=hours,
        y=sto_signed,
        name="CVaR80 Dispatch",
        marker_color=PURPLE,
        opacity=0.82,
        hovertemplate="%{y:+.2f} MW<extra></extra>",
    ),
    row=2,
    col=1,
    secondary_y=False,
)
fig.add_trace(
    go.Scatter(
        x=hours,
        y=h_ens["soc_end"] * 100.0,
        mode="lines+markers",
        marker={"size": 4},
        line={"color": TEAL, "width": 2.0},
        name="ens_ewa SOC %",
        hovertemplate="%{y:.1f}%<extra></extra>",
    ),
    row=2,
    col=1,
    secondary_y=True,
)
fig.add_trace(
    go.Scatter(
        x=hours,
        y=h_sto["soc_end"] * 100.0,
        mode="lines",
        line={"color": VERMILION, "width": 2.0, "dash": "dot"},
        name="CVaR80 SOC %",
        hovertemplate="%{y:.1f}%<extra></extra>",
    ),
    row=2,
    col=1,
    secondary_y=True,
)

# Row 3: Renewable generation stacked area + Load forecast line
fig.add_trace(
    go.Scatter(
        x=p_day["hour"],
        y=p_day["solar_mw"],
        mode="lines",
        stackgroup="ren",
        line={"width": 0.5, "color": ORANGE},
        fillcolor="rgba(230, 159, 0, 0.58)",
        name="Solar Forecast",
        hovertemplate="%{y:,.0f} MW<extra></extra>",
    ),
    row=3,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=p_day["hour"],
        y=p_day["wind_onshore_mw"],
        mode="lines",
        stackgroup="ren",
        line={"width": 0.5, "color": SKY},
        fillcolor="rgba(86, 180, 233, 0.62)",
        name="Wind Onshore",
        hovertemplate="%{y:,.0f} MW<extra></extra>",
    ),
    row=3,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=p_day["hour"],
        y=p_day["wind_offshore_mw"],
        mode="lines",
        stackgroup="ren",
        line={"width": 0.5, "color": BLUE},
        fillcolor="rgba(0, 114, 178, 0.72)",
        name="Wind Offshore",
        hovertemplate="%{y:,.0f} MW<extra></extra>",
    ),
    row=3,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=p_day["hour"],
        y=p_day["load_forecast_mw"],
        mode="lines",
        line={"color": "#1F2937", "width": 2.3},
        name="Load Forecast",
        hovertemplate="%{y:,.0f} MW<extra></extra>",
    ),
    row=3,
    col=1,
)

fig.update_layout(barmode="group")
apply_plotly_theme(
    fig,
    title=None,
    height=810,
    top_margin=98,
    bottom_margin=52,
    left_margin=66,
    right_margin=60,
    legend_y=1.038,
)
# Keep subplot titles crisp and uncollided
for ann in fig.layout.annotations:
    ann.font = {"size": 12, "color": NAVY}
fig.update_yaxes(title_text="EUR/MWh", row=1, col=1)
fig.update_yaxes(title_text="+Dis / -Ch (MW)", range=[-1.15, 1.15], row=2, col=1, secondary_y=False)
fig.update_yaxes(
    title_text="SOC (%)",
    range=[-5, 105],
    tickvals=[0, 25, 50, 75, 100],
    showgrid=False,
    row=2,
    col=1,
    secondary_y=True,
)
fig.update_yaxes(title_text="MW", rangemode="tozero", row=3, col=1)
fig.update_xaxes(title_text="Delivery Hour (Europe/Berlin, 0–23)", dtick=1, range=[-0.6, 23.6], row=3, col=1)

st.plotly_chart(fig, width="stretch", theme=None)

# Diagnostics caption with causal EWA weights & SOC boundary
if not ewa_day.empty:
    ew = ewa_day.iloc[0]
    st.caption(
        f"Solver termination: ens_ewa={ens_row['termination']}, stochastic_ewa={sto_row['termination']} | "
        f"SOC init→end: ens_ewa {float(ens_row['soc_init']) * 100:.0f}%→{float(ens_row['soc_end']) * 100:.0f}%, "
        f"CVaR80 {float(sto_row['soc_init']) * 100:.0f}%→{float(sto_row['soc_end']) * 100:.0f}% | "
        f"Online EWA weights: lear_short {float(ew['w_lear_short']):.1%}, "
        f"lear_long {float(ew['w_lear_long']):.1%}, lgbm {float(ew['w_lgbm']):.1%} | "
        f"Expert disagreement std: {float(ew['expert_std_mean_eur_mwh']):.1f} EUR/MWh."
    )

# Compact hourly numeric audit table (explicitly merged on delivery hour)
with st.expander("View Hourly Dispatch & Forecast Table (24 Hours)", expanded=False):
    h_merged = (
        h_ens[["hour", "price_da_eur_mwh", "forecast_price_eur_mwh", "p10_eur_mwh", "p90_eur_mwh", "p_ch_mw", "p_dis_mw", "soc_end"]]
        .merge(
            h_sto[["hour", "p_ch_mw", "p_dis_mw", "soc_end"]].rename(
                columns={"p_ch_mw": "sto_p_ch_mw", "p_dis_mw": "sto_p_dis_mw", "soc_end": "sto_soc_end"}
            ),
            on="hour",
            how="inner",
            validate="one_to_one",
        )
        .merge(
            p_day[["hour", "solar_mw", "wind_total_mw", "load_forecast_mw"]],
            on="hour",
            how="inner",
            validate="one_to_one",
        )
        .sort_values("hour")
    )
    merged_tbl = pd.DataFrame(
        {
            "Hour": h_merged["hour"].astype(int).to_numpy(),
            "Realized DA": [f"{v:,.2f}" for v in h_merged["price_da_eur_mwh"]],
            "ens_ewa Fcst": [f"{v:,.2f}" for v in h_merged["forecast_price_eur_mwh"]],
            "P10": [f"{v:,.1f}" for v in h_merged["p10_eur_mwh"]],
            "P90": [f"{v:,.1f}" for v in h_merged["p90_eur_mwh"]],
            "ens Ch/Dis MW": [f"{d - c:+.2f}" for d, c in zip(h_merged["p_dis_mw"], h_merged["p_ch_mw"])],
            "ens SOC %": [f"{v * 100:.0f}%" for v in h_merged["soc_end"]],
            "CVaR Ch/Dis MW": [f"{d - c:+.2f}" for d, c in zip(h_merged["sto_p_dis_mw"], h_merged["sto_p_ch_mw"])],
            "CVaR SOC %": [f"{v * 100:.0f}%" for v in h_merged["sto_soc_end"]],
            "Solar MW": [f"{v:,.0f}" for v in h_merged["solar_mw"]],
            "Wind MW": [f"{v:,.0f}" for v in h_merged["wind_total_mw"]],
            "Load MW": [f"{v:,.0f}" for v in h_merged["load_forecast_mw"]],
        }
    )
    render_html_table(merged_tbl, alignments=["center"] + ["right"] * 11)

render_footer()
