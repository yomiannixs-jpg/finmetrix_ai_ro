from __future__ import annotations
import numpy as np
import pandas as pd

def realized_volatility(returns: pd.Series, freq="W-FRI") -> pd.Series:
    r = returns.dropna()
    rv = r.pow(2).resample(freq).sum(min_count=2).pow(0.5)
    return rv.dropna()

def hist_mean_forecast(rv: pd.Series, window: int = 52) -> pd.Series:
    return rv.rolling(window, min_periods=max(10, window//3)).mean().shift(1)

def gbm_vol_forecast(returns: pd.Series, freq="W-FRI", window_weeks: int = 104) -> pd.Series:
    wk = returns.resample(freq).sum(min_count=2).dropna()
    return wk.rolling(window_weeks, min_periods=max(20, window_weeks//3)).std().shift(1).abs()

def arima_forecast(rv: pd.Series, order=(1,0,1), refit_every=8) -> pd.Series:
    from statsmodels.tsa.arima.model import ARIMA
    rv = rv.dropna()
    idx = rv.index
    fc = pd.Series(index=idx, dtype=float)
    fit = None
    last_fit = None
    for i in range(len(idx)):
        if i < 30:
            continue
        if fit is None or last_fit is None or (i-last_fit) >= refit_every:
            try:
                fit = ARIMA(rv.iloc[:i], order=order).fit()
            except Exception:
                fit = None
            last_fit = i
        if fit is not None:
            try:
                fc.iloc[i] = float(fit.forecast(1).iloc[0])
            except Exception:
                pass
    return fc

def garch_forecast(rv: pd.Series, refit_every=8) -> pd.Series:
    from arch import arch_model
    s = rv.dropna()
    idx = s.index
    fc = pd.Series(index=idx, dtype=float)
    fit = None
    last_fit = None
    for i in range(len(idx)):
        if i < 60:
            continue
        if fit is None or last_fit is None or (i-last_fit) >= refit_every:
            train = (s.iloc[:i].values - s.iloc[:i].mean())*100.0
            try:
                am = arch_model(train, vol="Garch", p=1, q=1, dist="normal", rescale=False)
                fit = am.fit(disp="off")
            except Exception:
                fit = None
            last_fit = i
        if fit is not None:
            try:
                f = fit.forecast(horizon=1)
                var = float(f.variance.values[-1,0])
                fc.iloc[i] = np.sqrt(max(var, 0.0))/100.0
            except Exception:
                pass
    return fc

def monte_carlo_vol_forecast(returns: pd.Series, freq="W-FRI", window_weeks=104, n_sims=2000, seed=42) -> pd.Series:
    rng = np.random.default_rng(seed)
    wk = returns.resample(freq).sum(min_count=2).dropna()
    idx = wk.index
    fc = pd.Series(index=idx, dtype=float)
    for i in range(len(idx)):
        if i < window_weeks:
            continue
        train = wk.iloc[i-window_weeks:i].values
        mu = float(np.mean(train))
        sd = float(np.std(train) + 1e-12)
        sims = rng.normal(mu, sd, size=n_sims)
        fc.iloc[i] = float(np.std(sims))
    return fc.shift(1)
