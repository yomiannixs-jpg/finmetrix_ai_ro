from __future__ import annotations
import io
import pandas as pd
import numpy as np

DATE_CANDS = ["Date","date","DATE","TradingDate","day","Day","timestamp","time"]

def _find_date_col(df: pd.DataFrame) -> str:
    for c in df.columns:
        lc = str(c).lower()
        if c in DATE_CANDS or "date" in lc or "time" in lc:
            return c
    tmp = pd.to_datetime(df.iloc[:,0], errors="coerce")
    if tmp.notna().mean() > 0.8:
        return df.columns[0]
    raise ValueError("Could not locate a date/time column. Please include a Date column.")

def _numeric_only(df: pd.DataFrame) -> pd.DataFrame:
    num = df.select_dtypes(include=[np.number]).copy()
    if num.shape[1] == 0:
        num = df.apply(pd.to_numeric, errors="coerce")
    num = num.replace([np.inf, -np.inf], np.nan).ffill().bfill()
    drop_keywords = ["volume","vol","turnover","qty","quantity"]
    vol_like = [c for c in num.columns if any(k in str(c).lower() for k in drop_keywords)]
    non_vol = [c for c in num.columns if c not in vol_like]
    if len(non_vol) >= 2 and len(vol_like) > 0:
        num = num[non_vol]
    keep = [c for c in num.columns if num[c].notna().mean() > 0.7]
    return num[keep]

def load_prices_from_upload(filename: str, content: bytes) -> pd.DataFrame:
    lower = filename.lower()
    if lower.endswith(".xlsx") or lower.endswith(".xls"):
        xl = pd.ExcelFile(io.BytesIO(content))
        if len(xl.sheet_names) >= 2:
            return _load_multisheet_xlsx(xl)
        df = xl.parse(xl.sheet_names[0])
        return _load_wide_or_long(df)
    if lower.endswith(".csv"):
        df = pd.read_csv(io.BytesIO(content))
        return _load_wide_or_long(df)
    raise ValueError("Unsupported file type. Please upload .xlsx/.xls or .csv")

def _load_multisheet_xlsx(xl: pd.ExcelFile) -> pd.DataFrame:
    frames = []
    for sh in xl.sheet_names:
        df = xl.parse(sh)
        if df.empty:
            continue
        date_col = _find_date_col(df)
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df = df.dropna(subset=[date_col]).sort_values(date_col).set_index(date_col)
        num = _numeric_only(df)
        if num.shape[1] == 0:
            continue
        frames.append(num.iloc[:,0].rename(str(sh)))
    if len(frames) < 2:
        raise ValueError("Multi-sheet detected but <2 usable sheets/series found.")
    wide = pd.concat(frames, axis=1).sort_index().ffill().bfill()
    return wide

def _load_wide_or_long(df: pd.DataFrame) -> pd.DataFrame:
    date_col = _find_date_col(df)
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col]).sort_values(date_col)

    id_candidates = ["Sector","sector","Index","index","Ticker","ticker","Name","name","Symbol","symbol"]
    price_candidates = ["PX_LAST","Close","CLOSE","Price","price","IndexValue","Value","value","Last","last"]

    id_col = next((c for c in df.columns if c in id_candidates), None)
    price_col = next((c for c in df.columns if str(c) in price_candidates), None)

    if id_col is not None and price_col is not None:
        wide = df.pivot_table(index=date_col, columns=id_col, values=price_col, aggfunc="last")
        wide = wide.sort_index().apply(pd.to_numeric, errors="coerce").ffill().bfill()
        keep = [c for c in wide.columns if wide[c].notna().mean() > 0.7]
        wide = wide[keep]
        if wide.shape[1] < 2:
            raise ValueError("Long format pivot produced <2 usable columns.")
        return wide

    wide = df.set_index(date_col)
    num = _numeric_only(wide)
    if num.shape[1] < 2:
        raise ValueError("Wide format found <2 usable numeric price columns.")
    return num
