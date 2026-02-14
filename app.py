from __future__ import annotations
import os
import numpy as np
import pandas as pd
import streamlit as st

import engine
from utils_data import load_prices_from_upload
from econometrics_models import realized_volatility, hist_mean_forecast, gbm_vol_forecast, arima_forecast, garch_forecast, monte_carlo_vol_forecast
from dm_tests import diebold_mariano
import interpretations

try:
    import tensorflow as tf  # noqa: F401
    TF_OK = True
except Exception:
    TF_OK = False

st.set_page_config(page_title="NGX Pro Terminal", layout="wide")

st.title("NGX Pro Terminal")
st.caption("Single-page Streamlit build (no pages/ folder) — avoids missing-page errors on Render.")

with st.sidebar:
    st.header("Navigation")
    section = st.selectbox("Go to", ["NGX Optimizer", "Strategy Lab", "Volatility Models", "About / Help"])
    st.divider()
    st.header("Upload")
    up = st.file_uploader("Upload XLSX/XLS/CSV", type=["xlsx","xls","csv"])
    st.caption("Multi-sheet XLSX: each sheet is one sector/index price series. Wide CSV/XLSX: Date + many columns.")
    st.caption(f"TensorFlow detected: **{TF_OK}** (LSTM not used in this final build).")

if "prices" not in st.session_state:
    st.session_state["prices"] = None
if "rets" not in st.session_state:
    st.session_state["rets"] = None
if "vol_chart_df" not in st.session_state:
    st.session_state["vol_chart_df"] = None

if up is not None:
    try:
        prices = load_prices_from_upload(up.name, up.getvalue())
        st.session_state["prices"] = prices
        st.session_state["rets"] = engine.to_log_returns(prices)
    except Exception as e:
        st.error(f"Failed to load file: {e}")

prices = st.session_state["prices"]
rets = st.session_state["rets"]

def require_data():
    if prices is None or rets is None or prices.empty or rets.empty:
        st.info("Upload a dataset first.")
        st.stop()

# --- NGX Optimizer ---
if section == "NGX Optimizer":
    st.subheader("NGX Optimizer")
    require_data()

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Prices (tail)**")
        st.dataframe(prices.tail(10), use_container_width=True)
    with c2:
        st.markdown("**Log returns (tail)**")
        st.dataframe(rets.tail(10), use_container_width=True)

    outdir = engine.ensure_outdir("outputs")

    if st.button("Run optimizer (equal-weight baseline) + generate outputs", type="primary"):
        w = np.ones(rets.shape[1]) / rets.shape[1]
        port = pd.Series(rets.values @ w, index=rets.index, name="portfolio_log")

        stats = engine.summarize_series(port, "Equal-Weight Baseline")
        stats.to_csv(os.path.join(outdir, "summary_stats.csv"), index=False)

        eq_path = os.path.join(outdir, "equity_curve.png")
        dd_path = os.path.join(outdir, "drawdown.png")
        engine.plot_equity(port, eq_path, "Equity Curve (Baseline)")
        engine.plot_drawdown(port, dd_path, "Drawdown (Baseline)")

        md_path = os.path.join(outdir, "interpretation.md")
        engine.write_interpretation_md(md_path, [
            ("Summary statistics", interpretations.interpret_portfolio_stats(stats)),
            ("Equity curve", "Compounded portfolio value from log returns (exp(cumsum)). Steady upward slope indicates consistent gains; flat/down periods indicate weak performance."),
            ("Drawdown", "Drawdown is the percent drop from the previous peak. Larger drawdowns indicate higher downside risk and longer recovery times."),
        ])

        pdf_path = os.path.join(outdir, "full_report.pdf")
        engine.build_simple_pdf(pdf_path, "NGX Pro Terminal — Summary Report", [
            "This PDF is generated automatically from the key outputs shown in the app.",
            interpretations.interpret_portfolio_stats(stats),
            "Equity curve: exp(cumsum(log returns)).",
            "Drawdown: (equity/peak - 1).",
        ])

        zip_path = os.path.join(outdir, "outputs_bundle.zip")
        engine.make_zip(outdir, zip_path)

        st.success("Outputs generated.")
        st.image(eq_path, caption="Equity curve", use_container_width=True)
        st.image(dd_path, caption="Drawdown", use_container_width=True)
        st.dataframe(stats, use_container_width=True)

        with open(md_path, "r", encoding="utf-8") as f:
            st.markdown(f.read())

        with open(zip_path, "rb") as f:
            st.download_button("Download outputs ZIP", f, file_name="outputs_bundle.zip", mime="application/zip")
        with open(pdf_path, "rb") as f:
            st.download_button("Download Full Professional Research Report (PDF)", f, file_name="full_report.pdf", mime="application/pdf")

# --- Strategy Lab ---
elif section == "Strategy Lab":
    st.subheader("Strategy Lab")
    require_data()

    window = st.slider("Rolling volatility window (days)", 10, 252, 63)
    if st.button("Run strategy comparison", type="primary"):
        ew = pd.Series(rets.values @ (np.ones(rets.shape[1])/rets.shape[1]), index=rets.index, name="Equal-Weight")

        vol = rets.rolling(window, min_periods=max(5, window//3)).std()
        inv = 1.0/(vol + 1e-12)
        w = inv.div(inv.sum(axis=1), axis=0).fillna(1.0/rets.shape[1])
        vs = (rets*w).sum(axis=1)

        stats = pd.concat([
            engine.summarize_series(ew, "Equal-Weight"),
            engine.summarize_series(vs, f"Vol-Scaled (window={window})"),
        ], ignore_index=True)

        st.dataframe(stats, use_container_width=True)
        st.line_chart(pd.DataFrame({
            "Equal-Weight": engine.equity_curve_from_log_returns(ew),
            "Vol-Scaled": engine.equity_curve_from_log_returns(vs),
        }).dropna(), height=320)

        st.markdown("### Plain-English interpretation")
        st.write(
            "Volatility-scaling increases weight in sectors that have been less volatile recently and reduces weight in more volatile sectors. "
            "If the Vol-Scaled strategy shows smaller drawdowns and comparable returns, it is a better risk-managed approach. "
            "If returns fall sharply, it may be over-penalizing sectors that are volatile but profitable."
        )

# --- Volatility Models ---
elif section == "Volatility Models":
    st.subheader("Volatility Forecasting Lab (ARIMA / GARCH / GBM / Monte Carlo)")
    require_data()

    freq = st.selectbox("Aggregation frequency", ["W-FRI", "W-MON", "W-WED"], index=0)
    train_frac = st.slider("Training fraction (OOS split)", 0.5, 0.9, 0.8, 0.05)
    refit_every = st.selectbox("Refit ARIMA/GARCH every (weeks)", [4, 8, 13, 26], index=1)
    window_weeks = st.selectbox("Rolling window (weeks) for GBM/MonteCarlo", [52, 78, 104, 156], index=2)

    if st.button("Run model comparison", type="primary"):
        mkt = rets.mean(axis=1)
        rv = realized_volatility(mkt, freq=freq)
        chart_df = pd.DataFrame({
            "Realized": rv,
            "HistMean": hist_mean_forecast(rv, window=52),
            "ARIMA": arima_forecast(rv, order=(1,0,1), refit_every=refit_every),
            "GARCH": garch_forecast(rv, refit_every=refit_every),
            "GBM": gbm_vol_forecast(mkt, freq=freq, window_weeks=window_weeks),
            "MonteCarlo": monte_carlo_vol_forecast(mkt, freq=freq, window_weeks=window_weeks, n_sims=2000),
        }).dropna(how="all")
        st.session_state["vol_chart_df"] = chart_df

    chart_df = st.session_state.get("vol_chart_df")
    if chart_df is None or chart_df.empty:
        st.info("Upload data and click 'Run model comparison' to generate forecasts.")
        st.stop()

    st.line_chart(chart_df.dropna(how="all"), height=360)
    st.markdown("### Forecast table (last 30 weeks)")
    st.dataframe(chart_df.tail(30), use_container_width=True)

    split = int(len(chart_df)*train_frac)
    oos = chart_df.iloc[split:].copy()

    st.markdown("### Out-of-sample error table (lower is better)")
    perf = []
    for m in [c for c in chart_df.columns if c != "Realized"]:
        err = (oos["Realized"] - oos[m]).values
        perf.append({"Model": m, "MAE": float(np.nanmean(np.abs(err))), "RMSE": float(np.sqrt(np.nanmean(err**2)))})
    perf_df = pd.DataFrame(perf).sort_values("RMSE")
    st.dataframe(perf_df, use_container_width=True)

    st.markdown("### Diebold–Mariano test (predictive accuracy)")
    base_model = st.selectbox("Compare all models against", ["HistMean", "ARIMA"], index=1)
    dm_rows = []
    for m in [c for c in chart_df.columns if c not in ("Realized", base_model)]:
        e1 = (oos["Realized"] - oos[base_model]).values
        e2 = (oos["Realized"] - oos[m]).values
        dm = diebold_mariano(e1, e2, h=1, power=2)
        dm_rows.append({"Model_1": base_model, "Model_2": m, **dm})
    dm_df = pd.DataFrame(dm_rows).sort_values("p_value")
    st.dataframe(dm_df, use_container_width=True)

    st.markdown("### Plain-English interpretation")
    st.write(interpretations.interpret_vol_table(chart_df))
    st.write(interpretations.interpret_dm(dm_df))

# --- About ---
else:
    st.subheader("About / Help")
    st.markdown("""
**What this fixes**
- Removes `st.page_link(...)` references that require a `pages/` folder.
- Keeps everything inside **one app.py** so Render always finds components.

**GitHub uploads failing**
If GitHub says it "can't process the file", it often means:
- You tried uploading a **ZIP** or **very large/binary** file in the web UI
- Or your browser timed out on many files

Use `git push` instead (I can give steps).
""")
