from __future__ import annotations
import pandas as pd

def interpret_portfolio_stats(stats: pd.DataFrame) -> str:
    if stats is None or stats.empty:
        return "No portfolio statistics were produced."
    r = stats.iloc[0]
    return (
        f"The strategy’s annualized return is {r['Ann.Return']:.2%} with annualized volatility {r['Ann.Vol']:.2%}. "
        f"The Sharpe ratio is {r['Sharpe']:.2f}, summarizing risk-adjusted performance. "
        f"Maximum drawdown is {r['MaxDD']:.2%}, which is the worst peak-to-trough decline."
    )

def interpret_vol_table(chart_df: pd.DataFrame) -> str:
    if chart_df is None or chart_df.empty:
        return "No forecast table is available yet."
    return (
        "The volatility chart overlays realized volatility with each model’s forecast. "
        "A model is better if its forecast tracks realized volatility closely over time, and if its OOS error metrics (MAE/RMSE) are lower."
    )

def interpret_dm(dm_df: pd.DataFrame) -> str:
    if dm_df is None or dm_df.empty:
        return "DM results are not available."
    return (
        "Diebold–Mariano (DM) compares forecast accuracy between two models. "
        "A p-value below 0.05 suggests statistically different accuracy. "
        "Use it with MAE/RMSE: the ‘best’ model should have both low error and strong DM evidence vs baselines."
    )
