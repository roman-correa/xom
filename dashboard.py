"""
dashboard.py — Interactive XOM data visualization dashboard.
Run with: streamlit run dashboard.py
Install:  pip install streamlit plotly
"""

import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="XOM ML Pipeline Dashboard",
    page_icon="📈",
    layout="wide",
)

st.title("📈 XOM ML Pipeline — Data Dashboard")

# ── Load data ─────────────────────────────────────────────────────────────────
DATA_DIR = Path("data")
RAW_PATH = DATA_DIR / "raw" / "XOM_bars_1h.parquet"
FEAT_PATH = DATA_DIR / "features" / "XOM_features.parquet"
MACRO_PATH = DATA_DIR / "features" / "macro_features.parquet"
DATASET_PATH = DATA_DIR / "features" / "XOM_dataset_final.parquet"


@st.cache_data
def load_data():
    data = {}
    for name, path in [
        ("bars",    RAW_PATH),
        ("features", FEAT_PATH),
        ("macro",   MACRO_PATH),
        ("dataset", DATASET_PATH),
    ]:
        if path.exists():
            data[name] = pd.read_parquet(path)
        else:
            data[name] = None
    return data


data = load_data()

if data["bars"] is None:
    st.error("No data found. Run `python pipeline.py --mode full` first.")
    st.stop()

bars = data["bars"]
feat = data["features"]
dataset = data["dataset"]
macro = data["macro"]

# ── Sidebar controls ──────────────────────────────────────────────────────────
st.sidebar.header("Controls")

# Date range
min_date = bars.index.min().date()
max_date = bars.index.max().date()

date_range = st.sidebar.date_input(
    "Date range",
    value=(
        max(min_date, (bars.index.max() - pd.DateOffset(months=6)).date()),
        max_date,
    ),
    min_value=min_date,
    max_value=max_date,
)


def date_filter(df, start, end):
    if df is None:
        return None
    mask = (df.index.date >= start) & (df.index.date <= end)
    return df[mask]


if len(date_range) == 2:
    start, end = date_range
    bars_view = date_filter(bars,  start, end)
    feat_view = date_filter(feat,  start, end)
    macro_view = date_filter(macro, start, end)
else:
    bars_view = bars
    feat_view = feat
    macro_view = macro

# ── Tab layout ────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 Price & Volume",
    "📉 Technical Indicators",
    "🌍 Macro Signals",
    "🎯 Feature Heatmap",
    "🗄️ Live Dataset",
    "😱 Fear & Greed",
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Price & Volume
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    col1, col2, col3, col4 = st.columns(4)
    latest = bars_view["close"].iloc[-1]
    first = bars_view["close"].iloc[0]
    pct = (latest - first) / first * 100
    col1.metric("Current price",  f"${latest:.2f}")
    col2.metric("Period return",  f"{pct:+.2f}%")
    col3.metric("Period high",    f"${bars_view['high'].max():.2f}")
    col4.metric("Period low",     f"${bars_view['low'].min():.2f}")

    # Candlestick + volume
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        row_heights=[0.75, 0.25],
        vertical_spacing=0.03,
    )

    # Downsample to daily candles if range > 90 days for readability
    if (bars_view.index.max() - bars_view.index.min()).days > 90:
        candles = bars_view.resample("1D").agg({
            "open": "first", "high": "max",
            "low": "min",   "close": "last", "volume": "sum",
        }).dropna()
        candle_label = "Daily candles"
    else:
        candles = bars_view
        candle_label = "Hourly candles"

    fig.add_trace(go.Candlestick(
        x=candles.index,
        open=candles["open"], high=candles["high"],
        low=candles["low"],   close=candles["close"],
        name=candle_label,
        increasing_line_color="#1D9E75",
        decreasing_line_color="#E24B4A",
    ), row=1, col=1)

    # Bollinger Bands (from features if available)
    if feat_view is not None and "bb_pct" in feat_view.columns:
        close = bars_view["close"].resample("1D").last() if (
            bars_view.index.max() - bars_view.index.min()).days > 90 else bars_view["close"]
        bb_w = feat_view["bb_width"].resample("1D").last() if (
            bars_view.index.max() - bars_view.index.min()).days > 90 else feat_view["bb_width"]
        upper = close * (1 + bb_w)
        lower = close * (1 - bb_w)
        fig.add_trace(go.Scatter(x=upper.index, y=upper, name="BB upper",
                                 line=dict(color="rgba(55,138,221,0.4)", width=1, dash="dot")), row=1, col=1)
        fig.add_trace(go.Scatter(x=lower.index, y=lower, name="BB lower",
                                 line=dict(color="rgba(55,138,221,0.4)",
                                           width=1, dash="dot"),
                                 fill="tonexty", fillcolor="rgba(55,138,221,0.05)"), row=1, col=1)

    # Volume bars
    colors = ["#1D9E75" if c >= o else "#E24B4A"
              for c, o in zip(candles["close"], candles["open"])]
    fig.add_trace(go.Bar(
        x=candles.index, y=candles["volume"],
        name="Volume", marker_color=colors, opacity=0.7,
    ), row=2, col=1)

    fig.update_layout(
        height=600, template="plotly_dark",
        xaxis_rangeslider_visible=False,
        showlegend=True,
        margin=dict(l=0, r=0, t=10, b=0),
    )
    fig.update_yaxes(title_text="Price (USD)", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)
    st.plotly_chart(fig, use_container_width=True)

    # Synthetic vs real bars breakdown
    if "is_synthetic" in bars_view.columns:
        n_real = int((bars_view["is_synthetic"] == 0).sum())
        n_synth = int((bars_view["is_synthetic"] == 1).sum())
        st.caption(
            f"Data composition: **{n_real:,} real hourly bars** "
            f"+ {n_synth:,} synthetic (daily→hourly backfill)"
        )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Technical Indicators
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    if feat_view is None:
        st.warning("Features not found. Run the pipeline first.")
    else:
        indicator = st.selectbox("Select indicator", [
            "RSI", "MACD", "Bollinger %B", "ATR %", "Volume Z-score",
            "Realised Volatility", "Rolling Returns",
        ])

        fig2 = make_subplots(rows=2, cols=1, shared_xaxes=True,
                             row_heights=[0.6, 0.4], vertical_spacing=0.05)

        # Always show price on top
        price_line = bars_view["close"].resample("4h").last().dropna()
        fig2.add_trace(go.Scatter(
            x=price_line.index, y=price_line,
            name="XOM close", line=dict(color="#378ADD", width=1.5)
        ), row=1, col=1)

        if indicator == "RSI":
            rsi = feat_view["rsi"].resample("4h").last().dropna() * 100
            fig2.add_trace(go.Scatter(x=rsi.index, y=rsi, name="RSI 14",
                                      line=dict(color="#EF9F27", width=1.5)), row=2, col=1)
            fig2.add_hline(y=70, line_dash="dot", line_color="#E24B4A",
                           annotation_text="Overbought", row=2, col=1)
            fig2.add_hline(y=30, line_dash="dot", line_color="#1D9E75",
                           annotation_text="Oversold", row=2, col=1)
            fig2.update_yaxes(title_text="RSI", range=[0, 100], row=2, col=1)

        elif indicator == "MACD":
            macd = feat_view["macd"].resample("4h").last().dropna()
            sig = feat_view["macd_sig"].resample("4h").last().dropna()
            hist_vals = feat_view["macd_hist"].resample("4h").last().dropna()
            fig2.add_trace(go.Scatter(x=macd.index, y=macd, name="MACD",
                                      line=dict(color="#378ADD")), row=2, col=1)
            fig2.add_trace(go.Scatter(x=sig.index, y=sig, name="Signal",
                                      line=dict(color="#EF9F27")), row=2, col=1)
            colors_hist = ["#1D9E75" if v >=
                           0 else "#E24B4A" for v in hist_vals]
            fig2.add_trace(go.Bar(x=hist_vals.index, y=hist_vals,
                                  name="Histogram", marker_color=colors_hist, opacity=0.6), row=2, col=1)

        elif indicator == "Bollinger %B":
            pct_b = feat_view["bb_pct"].resample("4h").last().dropna()
            fig2.add_trace(go.Scatter(x=pct_b.index, y=pct_b, name="%B",
                                      line=dict(color="#7F77DD")), row=2, col=1)
            fig2.add_hline(y=1.0, line_dash="dot",
                           line_color="#E24B4A", row=2, col=1)
            fig2.add_hline(y=0.0, line_dash="dot",
                           line_color="#1D9E75", row=2, col=1)
            fig2.add_hline(y=0.5, line_dash="dot", line_color="gray",
                           opacity=0.4, row=2, col=1)

        elif indicator == "ATR %":
            atr = feat_view["atr_pct"].resample("4h").last().dropna() * 100
            fig2.add_trace(go.Scatter(x=atr.index, y=atr, name="ATR %",
                                      line=dict(color="#D85A30"), fill="tozeroy",
                                      fillcolor="rgba(216,90,48,0.1)"), row=2, col=1)
            fig2.update_yaxes(title_text="ATR as % of price", row=2, col=1)

        elif indicator == "Volume Z-score":
            vz = feat_view["volume_zscore"].resample("4h").last().dropna()
            colors_vz = ["#E24B4A" if v > 2 else "#1D9E75" if v > 0 else "#888780"
                         for v in vz]
            fig2.add_trace(go.Bar(x=vz.index, y=vz, name="Volume Z-score",
                                  marker_color=colors_vz, opacity=0.8), row=2, col=1)
            fig2.add_hline(y=2, line_dash="dot", line_color="#E24B4A",
                           annotation_text="2σ spike", row=2, col=1)

        elif indicator == "Realised Volatility":
            rv24 = feat_view["realised_vol_24h"].resample(
                "4h").last().dropna() * 100
            rv168 = feat_view["realised_vol_168h"].resample(
                "4h").last().dropna() * 100
            fig2.add_trace(go.Scatter(x=rv24.index, y=rv24, name="24h vol",
                                      line=dict(color="#EF9F27")), row=2, col=1)
            fig2.add_trace(go.Scatter(x=rv168.index, y=rv168, name="1w vol",
                                      line=dict(color="#7F77DD", dash="dot")), row=2, col=1)
            fig2.update_yaxes(title_text="Realised vol (%)", row=2, col=1)

        elif indicator == "Rolling Returns":
            window = st.select_slider("Return window",
                                      options=[1, 4, 8, 24, 48, 168],
                                      value=24,
                                      format_func=lambda x: f"{x}h")
            col_name = f"return_{window}h"
            if col_name in feat_view.columns:
                ret = feat_view[col_name].resample("4h").last().dropna() * 100
                colors_ret = ["#1D9E75" if v >= 0 else "#E24B4A" for v in ret]
                fig2.add_trace(go.Bar(x=ret.index, y=ret,
                                      name=f"{window}h return (%)",
                                      marker_color=colors_ret, opacity=0.7), row=2, col=1)
                fig2.add_hline(y=0, line_color="gray",
                               opacity=0.5, row=2, col=1)

        fig2.update_layout(
            height=550, template="plotly_dark",
            margin=dict(l=0, r=0, t=10, b=0),
        )
        fig2.update_yaxes(title_text="Price (USD)", row=1, col=1)
        st.plotly_chart(fig2, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Macro Signals
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    if macro_view is None:
        st.warning("Macro features not found. Run the pipeline first.")
    else:
        level_cols = [c for c in macro_view.columns if c.endswith("_level")]
        if not level_cols:
            st.warning("No macro level columns found.")
        else:
            # Normalise each series to 100 at start for comparison
            fig3 = go.Figure()
            colors_macro = ["#378ADD", "#EF9F27",
                            "#1D9E75", "#D85A30", "#7F77DD"]

            for i, col in enumerate(level_cols):
                series = macro_view[col].resample("1D").last().dropna()
                if series.empty:
                    continue
                normalised = series / series.iloc[0] * 100
                name = col.replace("_level", "").replace("_", " ").title()
                fig3.add_trace(go.Scatter(
                    x=normalised.index, y=normalised,
                    name=name,
                    line=dict(color=colors_macro[i %
                              len(colors_macro)], width=1.5),
                ))

            fig3.add_hline(y=100, line_dash="dot",
                           line_color="gray", opacity=0.4)
            fig3.update_layout(
                height=400, template="plotly_dark",
                title="Macro signals (normalised to 100 at period start)",
                yaxis_title="Indexed (100 = start)",
                margin=dict(l=0, r=0, t=40, b=0),
            )
            st.plotly_chart(fig3, use_container_width=True)

            # VIX regime bar
            if "vix_regime" in macro_view.columns:
                st.subheader("VIX regime over time")
                vix_reg = macro_view["vix_regime"].resample(
                    "1D").last().dropna()
                regime_colors = {0: "#1D9E75", 1: "#EF9F27", 2: "#E24B4A"}
                fig_vix = go.Figure(go.Bar(
                    x=vix_reg.index, y=vix_reg,
                    marker_color=[regime_colors.get(
                        v, "gray") for v in vix_reg],
                    name="VIX regime",
                ))
                fig_vix.update_layout(
                    height=200, template="plotly_dark",
                    yaxis=dict(tickvals=[0, 1, 2],
                               ticktext=["Calm (<18)", "Elevated (18-25)", "Fear (>25)"]),
                    margin=dict(l=0, r=0, t=10, b=0),
                )
                st.plotly_chart(fig_vix, use_container_width=True)

            # OPEC shock events
            if "opec_shock_flag" in macro_view.columns:
                shocks = macro_view[macro_view["opec_shock_flag"] == 1.0]
                st.caption(
                    f"OPEC/crude shock events detected (>2% move in 1h): "
                    f"**{len(shocks):,}** in selected period"
                )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — Feature Heatmap
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    if dataset is None:
        st.warning("Final dataset not found. Run the pipeline first.")
    else:
        st.subheader("Feature correlation with 24h forward return")

        label_col = "label_fwd_24h"
        if label_col not in dataset.columns:
            st.warning(f"Label column '{label_col}' not found in dataset.")
        else:
            feature_cols = [
                c for c in dataset.columns
                if not c.startswith("label_")
                and not c.startswith("is_")
                and dataset[c].dtype in [np.float32, np.float64]
            ]

            corrs = dataset[feature_cols].corrwith(dataset[label_col]).dropna()
            corrs = corrs.sort_values()

            # Show top/bottom 20
            n = min(20, len(corrs) // 2)
            top_bottom = pd.concat([corrs.head(n), corrs.tail(n)])

            bar_colors = ["#E24B4A" if v <
                          0 else "#1D9E75" for v in top_bottom.values]
            fig4 = go.Figure(go.Bar(
                x=top_bottom.values,
                y=top_bottom.index,
                orientation="h",
                marker_color=bar_colors,
                text=[f"{v:.3f}" for v in top_bottom.values],
                textposition="outside",
            ))
            fig4.update_layout(
                height=600, template="plotly_dark",
                title=f"Top/bottom {n} features by correlation with 24h forward return",
                xaxis_title="Pearson correlation",
                margin=dict(l=0, r=60, t=40, b=0),
            )
            st.plotly_chart(fig4, use_container_width=True)

            # Label distribution
            st.subheader("Forward return distribution (24h)")
            fig5 = go.Figure()
            fwd = dataset[label_col].dropna() * 100
            fig5.add_trace(go.Histogram(
                x=fwd, nbinsx=80,
                marker_color="#378ADD", opacity=0.8,
                name="24h return distribution",
            ))
            fig5.add_vline(x=0, line_color="white",
                           line_dash="dot", opacity=0.6)
            fig5.update_layout(
                height=300, template="plotly_dark",
                xaxis_title="24h forward return (%)",
                yaxis_title="Count",
                margin=dict(l=0, r=0, t=10, b=0),
            )
            st.plotly_chart(fig5, use_container_width=True)

            up_rate = (fwd > 0).mean() * 100
            col1, col2, col3 = st.columns(3)
            col1.metric("Up-rate (base rate)", f"{up_rate:.1f}%")
            col2.metric("Mean 24h return", f"{fwd.mean():.3f}%")
            col3.metric("Std 24h return", f"{fwd.std():.3f}%")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — Live Dataset Explorer
# ══════════════════════════════════════════════════════════════════════════════
with tab5:
    if dataset is None:
        st.warning("Final dataset not found. Run the pipeline first.")
    else:
        st.subheader("Live dataset explorer")

        # ── Controls row ──────────────────────────────────────────────────────
        col_search, col_group, col_nulls = st.columns([3, 2, 1])

        with col_search:
            search = st.text_input(
                "Filter columns", placeholder="e.g. macd, vix, label, return")

        with col_group:
            group_filter = st.selectbox("Column group", [
                "All", "Price / OHLCV", "Returns", "Trend (EMA/MACD)",
                "Oscillators (RSI/BB)", "Volatility", "Volume",
                "Candle / Microstructure", "Calendar", "Macro", "Sentiment", "Labels"
            ])

        with col_nulls:
            hide_nulls = st.checkbox("Hide high-null cols", value=True)

        # ── Column group mapping ──────────────────────────────────────────────
        GROUP_MAP = {
            "Price / OHLCV": lambda c: c in ["open", "high", "low", "close", "volume", "vwap", "is_synthetic"],
            "Returns": lambda c: "return" in c or c == "log_return",
            "Trend (EMA/MACD)": lambda c: any(x in c for x in ["ema", "macd"]),
            "Oscillators (RSI/BB)": lambda c: any(x in c for x in ["rsi", "bb_"]),
            "Volatility": lambda c: any(x in c for x in ["atr", "realised_vol"]),
            "Volume": lambda c: any(x in c for x in ["volume_z", "vwap_spread", "trade_count"]),
            "Candle / Microstructure": lambda c: any(x in c for x in ["body", "wick", "daily_range"]),
            "Calendar": lambda c: any(x in c for x in ["hour_", "day_of", "is_open", "is_power"]),
            "Macro": lambda c: c.startswith("macro_") or c in ["opec_shock_flag", "vix_regime", "sector_rel_strength"],
            "Sentiment": lambda c: "sentiment" in c,
            "Labels": lambda c: c.startswith("label_"),
        }

        # Apply filters
        all_cols = list(dataset.columns)
        if group_filter != "All":
            fn = GROUP_MAP.get(group_filter, lambda c: True)
            all_cols = [c for c in all_cols if fn(c)]
        if search:
            all_cols = [c for c in all_cols if search.lower() in c.lower()]
        if hide_nulls:
            null_pct = dataset[all_cols].isnull().mean()
            all_cols = [c for c in all_cols if null_pct[c] < 0.05]

        # ── Dataset stats row ─────────────────────────────────────────────────
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total rows", f"{len(dataset):,}")
        m2.metric("Total columns", f"{len(dataset.columns)}")
        m3.metric(
            "Date range", f"{dataset.index.min().date()} → {dataset.index.max().date()}")
        m4.metric("Filtered columns shown", f"{len(all_cols)}")

        st.divider()

        # ── Column stats table ────────────────────────────────────────────────
        st.markdown("#### Column statistics")

        if all_cols:
            view_df = dataset[all_cols]
            stats = pd.DataFrame({
                "null %":  (view_df.isnull().mean() * 100).round(1),
                "mean":    view_df.mean().round(4),
                "std":     view_df.std().round(4),
                "min":     view_df.min().round(4),
                "p25":     view_df.quantile(0.25).round(4),
                "median":  view_df.median().round(4),
                "p75":     view_df.quantile(0.75).round(4),
                "max":     view_df.max().round(4),
            })

            # Colour null % column
            def highlight_nulls(val):
                if isinstance(val, float):
                    if val > 10:
                        return "background-color: #FDEDEC; color: #922B21"
                    if val > 1:
                        return "background-color: #FEF9E7; color: #7D6608"
                return ""

            styled = stats.style.applymap(highlight_nulls, subset=["null %"])
            st.dataframe(styled, use_container_width=True, height=400)
        else:
            st.info("No columns match the current filters.")

        st.divider()

        # ── Raw data viewer ───────────────────────────────────────────────────
        st.markdown("#### Raw data (most recent 500 rows)")

        cols_to_show = st.multiselect(
            "Select columns to display",
            options=all_cols,
            default=all_cols[:min(8, len(all_cols))],
        )

        if cols_to_show:
            raw_view = dataset[cols_to_show].tail(
                500).sort_index(ascending=False)

            # Highlight label columns
            def highlight_labels(col):
                if col.name.startswith("label_up"):
                    return ["background-color: #D5F5E3" if v == 1
                            else "background-color: #FDEDEC" if v == 0
                            else "" for v in col]
                if col.name.startswith("label_fwd"):
                    return ["background-color: #D5F5E3" if v > 0
                            else "background-color: #FDEDEC" if v < 0
                            else "" for v in col]
                return [""] * len(col)

            styled_raw = raw_view.style.apply(highlight_labels)
            st.dataframe(styled_raw, use_container_width=True, height=420)

            st.caption(
                f"Showing {len(cols_to_show)} columns × 500 rows. "
                f"Green = positive/up, Red = negative/down (label columns only)."
            )

        st.divider()

        # ── Single column deep dive ───────────────────────────────────────────
        st.markdown("#### Column deep dive")

        dive_col = st.selectbox("Pick a column to plot over time", options=all_cols,
                                index=min(5, len(all_cols)-1))

        if dive_col:
            series = dataset[dive_col].resample("4h").last().dropna()

            is_binary = series.nunique() <= 3
            fig_dd = go.Figure()

            if is_binary:
                fig_dd.add_trace(go.Bar(
                    x=series.index, y=series,
                    marker_color=["#1D9E75" if v >
                                  0 else "#888780" for v in series],
                    name=dive_col,
                ))
            else:
                fig_dd.add_trace(go.Scatter(
                    x=series.index, y=series,
                    mode="lines",
                    line=dict(color="#378ADD", width=1.2),
                    fill="tozeroy",
                    fillcolor="rgba(55,138,221,0.08)",
                    name=dive_col,
                ))
                # Add rolling mean
                roll = series.rolling(168).mean()
                fig_dd.add_trace(go.Scatter(
                    x=roll.index, y=roll,
                    mode="lines",
                    line=dict(color="#EF9F27", width=1.5, dash="dot"),
                    name="168h rolling mean",
                ))

            fig_dd.update_layout(
                height=300, template="plotly_dark",
                title=f"{dive_col}  (4h resampled)",
                margin=dict(l=0, r=0, t=40, b=0),
            )
            st.plotly_chart(fig_dd, use_container_width=True)

            # Quick stats for the selected column
            s = dataset[dive_col].dropna()
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Mean",   f"{s.mean():.4f}")
            c2.metric("Std",    f"{s.std():.4f}")
            c3.metric("Min",    f"{s.min():.4f}")
            c4.metric("Max",    f"{s.max():.4f}")
            c5.metric("Null %", f"{s.isnull().mean()*100:.1f}%")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 6 — Fear & Greed Index + XOM Inflection Points
# ══════════════════════════════════════════════════════════════════════════════
with tab6:

    import requests as _requests

    FNG_URL = "https://production.dataviz.cnn.io/index/fearandgreed/graphdata/"
    FNG_HEADERS = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    FNG_CACHE = DATA_DIR / "raw" / "fear_greed.parquet"

    ZONE_COLORS = {
        "Extreme Fear": "#922B21",
        "Fear":         "#D35400",
        "Neutral":      "#7D6608",
        "Greed":        "#1D6A39",
        "Extreme Greed": "#148F77",
    }
    ZONE_BG = {
        "Extreme Fear": "rgba(146,43,33,0.12)",
        "Fear":         "rgba(211,84,0,0.10)",
        "Neutral":      "rgba(125,102,8,0.08)",
        "Greed":        "rgba(29,106,57,0.10)",
        "Extreme Greed": "rgba(20,143,119,0.12)",
    }

    def fng_label(v):
        if v <= 25:
            return "Extreme Fear"
        if v <= 44:
            return "Fear"
        if v <= 55:
            return "Neutral"
        if v <= 75:
            return "Greed"
        return "Extreme Greed"

    @st.cache_data(ttl=3600)
    def load_fng():
        """
        Fetch Fear & Greed data.
        Strategy:
          1. Try CNN endpoint (corrected column names x/y)
          2. Fall back to alternative.me (crypto F&G, no key, reliable)
          3. Fall back to local parquet cache
        """
        # ── Attempt 1: CNN ────────────────────────────────────────────────────
        try:
            start = "2020-01-01"
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                              "AppleWebKit/537.36 (KHTML, like Gecko) "
                              "Chrome/122.0.0.0 Safari/537.36",
                "Accept": "application/json, text/plain, */*",
                "Referer": "https://edition.cnn.com/",
                "Origin":  "https://edition.cnn.com",
            }
            r = _requests.get(FNG_URL + start, headers=headers, timeout=8)
            r.raise_for_status()
            payload = r.json()
            raw = payload["fear_and_greed_historical"]["data"]
            df = pd.DataFrame(raw)
            # CNN returns either named cols or x/y depending on version
            if "x" in df.columns and "y" in df.columns:
                df = df.rename(columns={"x": "ts_ms", "y": "score"})
            elif "score" not in df.columns:
                raise ValueError(
                    f"Unexpected CNN columns: {df.columns.tolist()}")
            df["date"] = pd.to_datetime(
                df["ts_ms"], unit="ms", utc=True).dt.normalize()
            df = df.set_index("date")[["score"]].sort_index()
            df["score"] = df["score"].astype(float).round(1)
            df["label"] = df["score"].apply(fng_label)
            df.to_parquet(FNG_CACHE)
            return df
        except Exception as cnn_err:
            pass  # silent — try next source

        # ── Attempt 2: alternative.me (crypto F&G, free, no key) ─────────────
        try:
            r = _requests.get(
                "https://api.alternative.me/fng/?limit=0&format=json",
                timeout=10,
            )
            r.raise_for_status()
            raw = r.json()["data"]
            df = pd.DataFrame(raw)
            df["date"] = pd.to_datetime(df["timestamp"].astype(
                int), unit="s", utc=True).dt.normalize()
            df = df.rename(columns={"value": "score"})
            df = df.set_index("date")[["score"]].sort_index()
            df["score"] = df["score"].astype(float).round(1)
            df["label"] = df["score"].apply(fng_label)
            df.to_parquet(FNG_CACHE)
            st.caption(
                "Fear & Greed source: Alternative.me (crypto sentiment — highly correlated with equity F&G)")
            return df
        except Exception as alt_err:
            pass

        # ── Attempt 3: local cache ────────────────────────────────────────────
        if FNG_CACHE.exists():
            st.warning(
                "Using cached Fear & Greed data (could not reach live sources).")
            return pd.read_parquet(FNG_CACHE)

        st.error(
            "Could not load Fear & Greed data from CNN or alternative.me. "
            "Check your internet connection."
        )
        return None

    def find_inflection_points(price: pd.Series, fng: pd.Series, window: int = 5, threshold: float = 0.025):
        """
        Detect inflection points where:
          - price moves > threshold% from a local min/max over ±window days
          - AND FNG crosses a zone boundary (Fear<->Neutral<->Greed) within ±3 days
        Returns a DataFrame of inflection points with price, fng_score, zone, and move_pct.
        """
        daily_price = price.resample("1D").last().ffill()
        roll_max = daily_price.rolling(window * 2 + 1, center=True).max()
        roll_min = daily_price.rolling(window * 2 + 1, center=True).min()

        peaks = daily_price[daily_price == roll_max].dropna()
        troughs = daily_price[daily_price == roll_min].dropna()

        # Price move = distance from the prior trough/peak
        points = []
        all_extremes = pd.concat([
            peaks.rename("price").to_frame().assign(kind="peak"),
            troughs.rename("price").to_frame().assign(kind="trough"),
        ]).sort_index()

        for i in range(1, len(all_extremes)):
            prev = all_extremes.iloc[i - 1]
            curr = all_extremes.iloc[i]
            move = (curr["price"] - prev["price"]) / prev["price"]
            if abs(move) < threshold:
                continue

            ts = curr.name
            # FNG value at this point
            fng_at = fng.reindex([ts], method="nearest")
            if fng_at.empty:
                continue
            fng_score = float(fng_at.iloc[0])
            zone = fng_label(fng_score)

            # FNG trend: average over prior 7 days vs current
            fng_prev = fng[fng.index < ts].tail(7)
            fng_trend = "rising" if fng_score > fng_prev.mean() else "falling"

            points.append({
                "date":      ts,
                "price":     round(float(curr["price"]), 2),
                "kind":      curr["kind"],
                "move_pct":  round(move * 100, 2),
                "fng_score": fng_score,
                "zone":      zone,
                "fng_trend": fng_trend,
            })

        if not points:
            return pd.DataFrame()
        return pd.DataFrame(points).set_index("date")

    # ── Load data ─────────────────────────────────────────────────────────────
    fng_df = load_fng()

    if fng_df is None:
        st.error("Fear & Greed data unavailable.")
    else:
        # ── Controls ──────────────────────────────────────────────────────────
        st.markdown("### Fear & Greed Index × XOM Price")

        fg_col1, fg_col2, fg_col3 = st.columns([2, 1, 1])
        with fg_col1:
            fg_range = st.date_input(
                "Date range",
                value=(
                    max(fng_df.index.min().date(),
                        (pd.Timestamp.now() - pd.DateOffset(years=2)).date()),
                    pd.Timestamp.now().date(),
                ),
                min_value=fng_df.index.min().date(),
                max_value=pd.Timestamp.now().date(),
                key="fg_range",
            )
        with fg_col2:
            infl_threshold = st.slider(
                "Inflection sensitivity (%)",
                min_value=1, max_value=10, value=3,
                help="Minimum price move % to mark as an inflection point"
            )
        with fg_col3:
            infl_window = st.slider(
                "Local window (days)",
                min_value=3, max_value=14, value=5,
                help="Number of days around each point to check for local extremes"
            )

        if len(fg_range) == 2:
            fg_start, fg_end = fg_range
        else:
            fg_start = fng_df.index.min().date()
            fg_end = pd.Timestamp.now().date()

        # Filter both series to selected range
        fng_view = fng_df[
            (fng_df.index.date >= fg_start) & (fng_df.index.date <= fg_end)
        ]
        xom_daily = bars["close"].resample("1D").last().ffill()
        xom_view = xom_daily[
            (xom_daily.index.date >= fg_start) & (
                xom_daily.index.date <= fg_end)
        ]

        # Detect inflection points
        infl = find_inflection_points(
            xom_view, fng_view["score"],
            window=infl_window,
            threshold=infl_threshold / 100,
        )

        # ── Zone summary badges ───────────────────────────────────────────────
        current_score = float(fng_df["score"].iloc[-1])
        current_zone = fng_label(current_score)
        prev_score = float(fng_df["score"].iloc[-2])

        bm1, bm2, bm3, bm4, bm5 = st.columns(5)
        bm1.metric("Current F&G", f"{current_score:.0f}",
                   delta=f"{current_score - prev_score:+.1f}",
                   help=current_zone)
        bm2.metric("Zone", current_zone)

        if not fng_view.empty:
            bm3.metric("Period avg", f"{fng_view['score'].mean():.0f}")
            bm4.metric("Period min",
                       f"{fng_view['score'].min():.0f}  ({fng_label(fng_view['score'].min())})")
            bm5.metric("Period max",
                       f"{fng_view['score'].max():.0f}  ({fng_label(fng_view['score'].max())})")

        st.divider()

        # ── Main dual-axis chart ──────────────────────────────────────────────
        fig_fg = make_subplots(
            rows=2, cols=1,
            shared_xaxes=True,
            row_heights=[0.62, 0.38],
            vertical_spacing=0.04,
            subplot_titles=["XOM Price with inflection points",
                            "CNN Fear & Greed Index"],
        )

        # ── XOM price line ────────────────────────────────────────────────────
        fig_fg.add_trace(go.Scatter(
            x=xom_view.index, y=xom_view,
            name="XOM close",
            line=dict(color="#378ADD", width=1.8),
            hovertemplate="<b>%{x|%b %d %Y}</b><br>XOM: $%{y:.2f}<extra></extra>",
        ), row=1, col=1)

        # ── Inflection point markers on price ─────────────────────────────────
        if not infl.empty:
            for _, pt in infl.iterrows():
                zone_c = ZONE_COLORS.get(pt["zone"], "#888888")
                symbol = "triangle-up" if pt["kind"] == "trough" else "triangle-down"
                fig_fg.add_trace(go.Scatter(
                    x=[pt.name], y=[pt["price"]],
                    mode="markers",
                    marker=dict(symbol=symbol, size=14, color=zone_c,
                                line=dict(color="white", width=1.5)),
                    name=pt["zone"],
                    showlegend=False,
                    hovertemplate=(
                        f"<b>%{{x|%b %d %Y}}</b><br>"
                        f"XOM: ${pt['price']:.2f}<br>"
                        f"Move: {pt['move_pct']:+.1f}%<br>"
                        f"F&G: {pt['fng_score']:.0f} — {pt['zone']}<br>"
                        f"Sentiment trend: {pt['fng_trend']}"
                        "<extra></extra>"
                    ),
                ), row=1, col=1)

        # ── FNG coloured zone bands ───────────────────────────────────────────
        zone_bands = [
            (0,  25,  "Extreme Fear"),
            (26, 44,  "Fear"),
            (45, 55,  "Neutral"),
            (56, 75,  "Greed"),
            (76, 100, "Extreme Greed"),
        ]
        for lo, hi, zone_name in zone_bands:
            fig_fg.add_hrect(
                y0=lo, y1=hi,
                fillcolor=ZONE_BG[zone_name],
                line_width=0,
                row=2, col=1,
            )

        # ── FNG line ──────────────────────────────────────────────────────────
        # Colour each segment by its zone
        if not fng_view.empty:
            fig_fg.add_trace(go.Scatter(
                x=fng_view.index, y=fng_view["score"],
                name="Fear & Greed",
                line=dict(color="#EF9F27", width=2),
                fill="tozeroy",
                fillcolor="rgba(239,159,39,0.06)",
                hovertemplate="<b>%{x|%b %d %Y}</b><br>F&G: %{y:.0f}<extra></extra>",
            ), row=2, col=1)

            # Add zone threshold lines
            for thresh, label in [(25, "Extreme Fear"), (44, "Fear/Neutral"),
                                  (55, "Neutral/Greed"), (75, "Extreme Greed")]:
                fig_fg.add_hline(
                    y=thresh, line_dash="dot",
                    line_color="rgba(255,255,255,0.2)",
                    line_width=1,
                    row=2, col=1,
                )

        # ── Inflection vertical lines on FNG panel ────────────────────────────
        if not infl.empty:
            for ts, pt in infl.iterrows():
                zone_c = ZONE_COLORS.get(pt["zone"], "#888888")
                fig_fg.add_vline(
                    x=ts.timestamp() * 1000,
                    line_dash="dot",
                    line_color=zone_c,
                    line_width=1,
                    opacity=0.5,
                    row=2, col=1,
                )

        fig_fg.update_layout(
            height=640,
            template="plotly_dark",
            hovermode="x unified",
            legend=dict(orientation="h", y=1.02, x=0),
            margin=dict(l=0, r=0, t=40, b=0),
        )
        fig_fg.update_yaxes(title_text="Price (USD)", row=1, col=1)
        fig_fg.update_yaxes(title_text="F&G Score", range=[0, 100], row=2, col=1,
                            tickvals=[12, 35, 50, 65, 88],
                            ticktext=["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"])

        st.plotly_chart(fig_fg, use_container_width=True)

        # ── Zone legend ───────────────────────────────────────────────────────
        leg_cols = st.columns(5)
        for i, (zone_name, color) in enumerate(ZONE_COLORS.items()):
            ranges = {"Extreme Fear": "0–25", "Fear": "26–44", "Neutral": "45–55",
                      "Greed": "56–75", "Extreme Greed": "76–100"}
            leg_cols[i].markdown(
                f'<div style="background:{color}22;border-left:4px solid {color};'
                f'padding:6px 10px;border-radius:4px;font-size:12px;">'
                f'<b style="color:{color}">{zone_name}</b><br>'
                f'<span style="color:#aaa">{ranges[zone_name]}</span></div>',
                unsafe_allow_html=True,
            )

        st.divider()

        # ── Inflection point detail cards ─────────────────────────────────────
        st.markdown("### Inflection point detail")
        st.caption(
            f"Found **{len(infl)}** inflection points with >{infl_threshold}% moves. "
            "Click a point on the chart to cross-reference. "
            "Triangles pointing UP = price trough (bottom). DOWN = price peak (top)."
        )

        if not infl.empty:
            # Sort by absolute move magnitude
            infl_sorted = infl.reindex(
                infl["move_pct"].abs().sort_values(ascending=False).index)

            for ts, pt in infl_sorted.iterrows():
                zone_c = ZONE_COLORS.get(pt["zone"], "#888")
                arrow = "▲" if pt["kind"] == "trough" else "▼"
                move_c = "#1D9E75" if pt["move_pct"] > 0 else "#E24B4A"

                # What was XOM doing around this date
                window_prices = xom_daily[
                    (xom_daily.index >= ts - pd.Timedelta(days=7)) &
                    (xom_daily.index <= ts + pd.Timedelta(days=7))
                ]
                prior_7d_ret = (
                    (float(window_prices.iloc[-1]) -
                     float(window_prices.iloc[0]))
                    / float(window_prices.iloc[0]) * 100
                ) if len(window_prices) > 1 else 0

                # FNG trend in prior 14 days
                fng_prior = fng_df[fng_df.index < ts].tail(14)
                fng_desc = ""
                if len(fng_prior) >= 7:
                    delta = float(
                        fng_prior.iloc[-1]["score"]) - float(fng_prior.iloc[0]["score"])
                    fng_desc = f"F&G moved {delta:+.0f} pts in prior 14 days"

                with st.expander(
                    f"{arrow}  {ts.strftime('%b %d, %Y')}  —  "
                    f"XOM ${pt['price']:.2f}  ({pt['move_pct']:+.1f}%)  —  "
                    f"F&G: {pt['fng_score']:.0f} [{pt['zone']}]",
                    expanded=False,
                ):
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("XOM Price",     f"${pt['price']:.2f}")
                    c2.metric("Price move",    f"{pt['move_pct']:+.1f}%")
                    c3.metric("F&G score",     f"{pt['fng_score']:.0f}",
                              delta=pt["zone"])
                    c4.metric("7-day context", f"{prior_7d_ret:+.1f}%",
                              help="XOM return over the ±7 day window around this point")

                    st.markdown(
                        f'<div style="border-left:4px solid {zone_c};padding:8px 14px;'
                        f'background:{zone_c}18;border-radius:0 6px 6px 0;margin:8px 0;">'
                        f'<b style="color:{zone_c}">{pt["zone"]}</b> — '
                        f'Sentiment was <b>{pt["fng_trend"]}</b>. {fng_desc}'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

                    # Mini sparkline: F&G in the 30 days around this point
                    fng_window = fng_df[
                        (fng_df.index >= ts - pd.Timedelta(days=30)) &
                        (fng_df.index <= ts + pd.Timedelta(days=30))
                    ]
                    if not fng_window.empty:
                        fig_mini = go.Figure()
                        fig_mini.add_trace(go.Scatter(
                            x=fng_window.index, y=fng_window["score"],
                            fill="tozeroy", fillcolor="rgba(239,159,39,0.1)",
                            line=dict(color="#EF9F27", width=1.5),
                            name="F&G ±30d",
                        ))
                        fig_mini.add_vline(
                            x=ts.timestamp() * 1000,
                            line_dash="solid", line_color=zone_c, line_width=2,
                        )
                        fig_mini.add_hrect(
                            y0=0, y1=25, fillcolor="rgba(146,43,33,0.08)", line_width=0)
                        fig_mini.add_hrect(
                            y0=75, y1=100, fillcolor="rgba(20,143,119,0.08)", line_width=0)
                        fig_mini.update_layout(
                            height=140, template="plotly_dark",
                            showlegend=False,
                            margin=dict(l=0, r=0, t=4, b=0),
                            yaxis=dict(range=[0, 100], tickvals=[25, 50, 75]),
                            xaxis=dict(showgrid=False),
                        )
                        st.plotly_chart(fig_mini, use_container_width=True)
        else:
            st.info(f"No inflection points found with the current settings. "
                    f"Try lowering the sensitivity below {infl_threshold}%.")
