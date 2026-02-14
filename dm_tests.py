from __future__ import annotations
import numpy as np
from scipy import stats

def diebold_mariano(e1: np.ndarray, e2: np.ndarray, h: int = 1, power: int = 2):
    e1 = np.asarray(e1, dtype=float)
    e2 = np.asarray(e2, dtype=float)
    m = np.isfinite(e1) & np.isfinite(e2)
    e1, e2 = e1[m], e2[m]
    if len(e1) < 20:
        return {"dm_stat": np.nan, "p_value": np.nan, "n": int(len(e1))}
    d = (np.abs(e1) - np.abs(e2)) if power == 1 else ((e1**2) - (e2**2))
    dbar = d.mean()
    T = len(d)
    gamma0 = np.var(d, ddof=1)
    var = gamma0
    for lag in range(1, h):
        cov = np.cov(d[lag:], d[:-lag], ddof=1)[0, 1]
        var += 2 * (1 - lag / h) * cov
    se = np.sqrt(var / T) if var > 0 else np.nan
    dm = dbar / se if (np.isfinite(se) and se > 0) else np.nan
    p = 2 * (1 - stats.t.cdf(np.abs(dm), df=T-1)) if np.isfinite(dm) else np.nan
    return {"dm_stat": float(dm), "p_value": float(p), "n": int(T)}
