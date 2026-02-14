from __future__ import annotations
import os, zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

def ensure_outdir(outdir: str) -> str:
    os.makedirs(outdir, exist_ok=True)
    return outdir

def to_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    rets = np.log(prices).diff()
    return rets.replace([np.inf, -np.inf], np.nan).dropna(how="all")

def equity_curve_from_log_returns(log_r: pd.Series) -> pd.Series:
    log_r = pd.Series(log_r).fillna(0.0)
    return np.exp(log_r.cumsum())

def drawdown_from_equity_curve(v: pd.Series) -> pd.Series:
    peak = v.cummax()
    return v/peak - 1.0

def ann_return(log_r: np.ndarray, freq=252) -> float:
    x = np.asarray(log_r, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.exp(np.mean(x)*freq) - 1.0) if x.size else np.nan

def ann_vol(log_r: np.ndarray, freq=252) -> float:
    x = np.asarray(log_r, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.std(x)*np.sqrt(freq)) if x.size else np.nan

def sharpe(log_r: np.ndarray, freq=252) -> float:
    x = np.asarray(log_r, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 10: 
        return np.nan
    sd = np.std(x)
    return float(np.mean(x)/sd*np.sqrt(freq)) if sd > 1e-12 else np.nan

def summarize_series(log_r: pd.Series, name: str, freq=252) -> pd.DataFrame:
    r = pd.Series(log_r).dropna()
    v = equity_curve_from_log_returns(r)
    dd = drawdown_from_equity_curve(v)
    return pd.DataFrame([{
        "Name": name,
        "Ann.Return": ann_return(r.values, freq=freq),
        "Ann.Vol": ann_vol(r.values, freq=freq),
        "Sharpe": sharpe(r.values, freq=freq),
        "MaxDD": float(dd.min()) if len(dd) else np.nan,
        "Obs": int(len(r)),
    }])

def plot_equity(log_r: pd.Series, outpath: str, title: str):
    v = equity_curve_from_log_returns(pd.Series(log_r).dropna())
    plt.figure(figsize=(10,4))
    plt.plot(v.index, v.values)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(outpath, dpi=160)
    plt.close()

def plot_drawdown(log_r: pd.Series, outpath: str, title: str):
    v = equity_curve_from_log_returns(pd.Series(log_r).dropna())
    dd = drawdown_from_equity_curve(v)
    plt.figure(figsize=(10,4))
    plt.plot(dd.index, dd.values)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(outpath, dpi=160)
    plt.close()

def write_interpretation_md(path: str, sections: list[tuple[str,str]]):
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Plain-English Interpretation\n\n")
        for title, body in sections:
            f.write(f"## {title}\n\n{body}\n\n")

def build_simple_pdf(pdf_path: str, title: str, paragraphs: list[str]):
    c = canvas.Canvas(pdf_path, pagesize=letter)
    width, height = letter
    x = 50
    y = height - 60
    c.setFont("Helvetica-Bold", 16)
    c.drawString(x, y, title)
    y -= 30
    c.setFont("Helvetica", 10)

    for p in paragraphs:
        words = p.split()
        line = ""
        for w in words:
            if c.stringWidth((line + " " + w).strip(), "Helvetica", 10) > (width - 2*x):
                c.drawString(x, y, line.strip())
                y -= 14
                line = w
                if y < 70:
                    c.showPage()
                    y = height - 60
                    c.setFont("Helvetica", 10)
            else:
                line += " " + w
        if line.strip():
            c.drawString(x, y, line.strip())
            y -= 18
        if y < 70:
            c.showPage()
            y = height - 60
            c.setFont("Helvetica", 10)
    c.save()

def make_zip(outdir: str, zip_path: str) -> str:
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(outdir):
            for fn in files:
                full = os.path.join(root, fn)
                arc = os.path.relpath(full, outdir)
                z.write(full, arcname=arc)
    return zip_path
