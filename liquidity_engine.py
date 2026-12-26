"""FRED-backed Global / US Net Liquidity Monitor (3-Pillar 0-100 Composite).

Fetches official Federal Reserve H.4.1 and market stress series from FRED,
normalizes all balance-sheet series to Billions of USD, computes:
  - Quantity Pillar (30%): US Net Liquidity (WALCL/1000 - WTREGEN/1000 - RRPONTSYD)
  - Impulse Pillar (50%): 26-week (6M) % rate of change of Net Liquidity
  - Stress Pillar (20%): Inverted equal-weight mean of CCC OAS, SOFR-EFFR, Broad USD

Writes:
  - data/liquidity_history.csv
  - docs/index.html
"""

from __future__ import annotations

import html
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
from plotly.subplots import make_subplots

FRED_OBSERVATIONS_URL = "https://api.stlouisfed.org/fred/series/observations"
OBSERVATION_START = "2015-01-01"
REQUEST_TIMEOUT_SEC = 30
MAX_RETRIES = 3

ROLLING_PCT_WEEKS = 252  # ~5-year lookback for 0-100 percentile scaling
MIN_PCT_PERIODS = 52
MOMENTUM_WEEKS = 26      # 6-month impulse
PROVISIONAL_WEEKS = 16   # Dashed zone (provisional lag window)
FLASH_WEEKS = 4          # Dotted zone (recent flash estimates)

DATA_OUTPUT_PATH = Path("data") / "liquidity_history.csv"
HTML_OUTPUT_PATH = Path("docs") / "index.html"
DOTENV_PATH = Path(".env")

# Verified FRED units:
#   WALCL       : Millions of USD (Weekly, Wednesday)      -> / 1000.0 => Billions USD
#   WTREGEN     : Millions of USD (Weekly, Wednesday avg)  -> / 1000.0 => Billions USD
#   RRPONTSYD   : Billions of USD (Daily)                  -> / 1.0    => Billions USD
#   BAMLH0A3HYC : Percent (Daily, ICE BofA CCC & Lower HY OAS)
#   SOFR        : Percent (Daily)
#   DFF         : Percent (Daily, Effective Fed Funds Rate)
#   DTWEXBGS    : Index (Daily, Nominal Broad Trade-Weighted USD)
FRED_SERIES: Dict[str, tuple[str, float]] = {
    "WALCL": ("fed_assets_bn", 1000.0),
    "WTREGEN": ("tga_bn", 1000.0),
    "RRPONTSYD": ("rrp_bn", 1.0),
    "BAMLH0A3HYC": ("ccc_oas_pct", 1.0),
    "SOFR": ("sofr_pct", 1.0),
    "DFF": ("effr_pct", 1.0),
    "DTWEXBGS": ("broad_usd", 1.0),
}

CSV_COLUMNS = [
    "fed_assets_bn",
    "tga_bn",
    "rrp_bn",
    "net_liquidity_bn",
    "liq_4w_bn",
    "liq_6m_roc_pct",
    "ccc_oas_pct",
    "sofr_effr_bps",
    "broad_usd",
    "qty_score",
    "impulse_score",
    "stress_score",
    "composite",
    "regime",
]

ROUND_DIGITS: Dict[str, int] = {
    "fed_assets_bn": 2,
    "tga_bn": 2,
    "rrp_bn": 2,
    "net_liquidity_bn": 2,
    "liq_4w_bn": 2,
    "liq_6m_roc_pct": 3,
    "ccc_oas_pct": 3,
    "sofr_effr_bps": 2,
    "broad_usd": 3,
    "qty_score": 2,
    "impulse_score": 2,
    "stress_score": 2,
    "composite": 2,
}


def load_dotenv_if_present(path: Path = DOTENV_PATH) -> None:
    """Load simple KEY=VALUE entries from a local .env file without overwriting env."""
    if not path.is_file():
        return
    try:
        content = path.read_text(encoding="utf-8")
    except OSError:
        return

    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
            value = value[1:-1]
        os.environ.setdefault(key, value)


def get_api_key() -> str:
    """Load .env if present and read FRED_API_KEY without ever hardcoding or logging it."""
    load_dotenv_if_present()
    api_key = os.environ.get("FRED_API_KEY", "").strip()
    if not api_key:
        print(
            "Error: FRED_API_KEY environment variable is not set.\n"
            "Set it in PowerShell or add it to a local .env file:\n"
            '  $env:FRED_API_KEY = "your_fred_api_key_here"\n'
            "  .venv\\Scripts\\python.exe liquidity_engine.py",
            file=sys.stderr,
        )
        sys.exit(1)
    return api_key


def fetch_fred_series(
    session: requests.Session,
    series_id: str,
    api_key: str,
    observation_start: str = OBSERVATION_START,
) -> pd.Series:
    """Fetch a single FRED series as a float pd.Series indexed by datetime.

    Error messages are sanitized so the request URL / API key is never leaked.
    """
    params = {
        "series_id": series_id,
        "api_key": api_key,
        "file_type": "json",
        "observation_start": observation_start,
    }

    last_reason = "unknown error"
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = session.get(
                FRED_OBSERVATIONS_URL,
                params=params,
                timeout=REQUEST_TIMEOUT_SEC,
            )
            if resp.status_code in (429, 500, 502, 503, 504):
                last_reason = f"HTTP {resp.status_code}"
                if attempt < MAX_RETRIES:
                    sleep_sec = 2 ** (attempt - 1)
                    print(f"Retry {attempt}/{MAX_RETRIES} for {series_id} ({last_reason}) in {sleep_sec}s...")
                    time.sleep(sleep_sec)
                    continue
                raise RuntimeError(
                    f"FRED request failed for '{series_id}' after {MAX_RETRIES} attempts ({last_reason})."
                ) from None

            if not resp.ok:
                raise RuntimeError(
                    f"FRED HTTP {resp.status_code} for series '{series_id}'."
                ) from None

            payload = resp.json()
            break
        except RuntimeError:
            raise
        except requests.RequestException as exc:
            last_reason = type(exc).__name__
            if attempt < MAX_RETRIES:
                sleep_sec = 2 ** (attempt - 1)
                print(f"Retry {attempt}/{MAX_RETRIES} for {series_id} ({last_reason}) in {sleep_sec}s...")
                time.sleep(sleep_sec)
                continue
            raise RuntimeError(
                f"Failed to fetch FRED series '{series_id}' after {MAX_RETRIES} attempts ({last_reason})."
            ) from None
        except ValueError:
            raise RuntimeError(
                f"Invalid JSON returned by FRED for series '{series_id}'."
            ) from None

    observations = payload.get("observations", [])
    dates = []
    values = []
    for obs in observations:
        raw_val = obs.get("value", "")
        if raw_val in ("", "."):
            continue
        try:
            values.append(float(raw_val))
            dates.append(obs["date"])
        except (TypeError, ValueError, KeyError):
            continue

    if not dates:
        return pd.Series(dtype="float64", name=series_id)

    series = pd.Series(values, index=pd.to_datetime(dates), name=series_id)
    return series[~series.index.duplicated(keep="last")].sort_index()


def rolling_percentile_rank(
    s: pd.Series,
    window: int = ROLLING_PCT_WEEKS,
    min_periods: int = MIN_PCT_PERIODS,
    invert: bool = False,
) -> pd.Series:
    """Compute a 0-100 rolling percentile rank of each value within its trailing window."""
    def _rank_last(arr: np.ndarray) -> float:
        valid = arr[~np.isnan(arr)]
        last = arr[-1]
        if np.isnan(last) or valid.size < min_periods:
            return np.nan
        # Average rank for ties, matching pandas rank(pct=True) * 100
        less = np.sum(valid < last)
        equal = np.sum(valid == last)
        avg_rank = less + (equal + 1.0) / 2.0
        return (avg_rank / valid.size) * 100.0

    pct = s.rolling(window=window, min_periods=min_periods).apply(_rank_last, raw=True)
    return (100.0 - pct) if invert else pct


def classify_regime(row: pd.Series) -> str:
    """Classify macro liquidity regime from Stress pillar and 0-100 Composite score."""
    stress = row.get("stress_score")
    composite = row.get("composite")

    if pd.notna(stress) and stress < 25.0:
        return "Stress / Risk-Off"
    if pd.notna(composite) and composite >= 60.0:
        return "Expansion (Risk-On)"
    if pd.notna(composite) and composite < 40.0:
        return "Contraction (Headwind)"
    return "Neutral / Chop"


def build_liquidity_dataset(raw_series: Dict[str, pd.Series]) -> pd.DataFrame:
    """Align raw FRED series to WALCL Wednesdays and compute 3-pillar scores."""
    if "WALCL" not in raw_series or raw_series["WALCL"].empty:
        raise ValueError("WALCL series is required and cannot be empty.")

    converted: Dict[str, pd.Series] = {}
    for series_id, (col_name, divisor) in FRED_SERIES.items():
        s = raw_series.get(series_id, pd.Series(dtype="float64"))
        converted[col_name] = s / divisor if not s.empty else s

    non_empty = [s for s in converted.values() if not s.empty]
    min_date = min(s.index.min() for s in non_empty)
    max_date = max(s.index.max() for s in non_empty)
    daily_index = pd.date_range(start=min_date, end=max_date, freq="D")

    daily_df = pd.DataFrame(index=daily_index)
    for col_name, s in converted.items():
        if not s.empty:
            daily_df[col_name] = s.reindex(daily_index).ffill(limit=10)
        else:
            daily_df[col_name] = np.nan

    walcl_dates = converted["fed_assets_bn"].index.sort_values()
    df = daily_df.reindex(walcl_dates).copy()
    df.index.name = "date"

    # Quantity Pillar: US Net Liquidity in Billions of USD
    df["net_liquidity_bn"] = df["fed_assets_bn"] - df["tga_bn"] - df["rrp_bn"]
    df["liq_4w_bn"] = df["net_liquidity_bn"].diff(4)
    df["liq_6m_roc_pct"] = df["net_liquidity_bn"].pct_change(MOMENTUM_WEEKS) * 100.0
    df["sofr_effr_bps"] = (df["sofr_pct"] - df["effr_pct"]) * 100.0

    # Pillar 1: Quantity (30% weight)
    df["qty_score"] = rolling_percentile_rank(
        df["net_liquidity_bn"], window=ROLLING_PCT_WEEKS, min_periods=MIN_PCT_PERIODS, invert=False
    )

    # Pillar 2: Impulse (50% weight)
    df["impulse_score"] = rolling_percentile_rank(
        df["liq_6m_roc_pct"], window=ROLLING_PCT_WEEKS, min_periods=MIN_PCT_PERIODS, invert=False
    )

    # Pillar 3: Stress / Collateral (20% weight, inverted so higher = healthier / looser)
    s_ccc = rolling_percentile_rank(
        df["ccc_oas_pct"], window=ROLLING_PCT_WEEKS, min_periods=MIN_PCT_PERIODS, invert=True
    )
    s_spread = rolling_percentile_rank(
        df["sofr_effr_bps"], window=ROLLING_PCT_WEEKS, min_periods=MIN_PCT_PERIODS, invert=True
    )
    s_usd = rolling_percentile_rank(
        df["broad_usd"], window=ROLLING_PCT_WEEKS, min_periods=MIN_PCT_PERIODS, invert=True
    )
    df["stress_score"] = pd.concat([s_ccc, s_spread, s_usd], axis=1).mean(axis=1, skipna=True)

    # Weighted 0-100 Composite
    df["composite"] = (
        0.50 * df["impulse_score"]
        + 0.30 * df["qty_score"]
        + 0.20 * df["stress_score"]
    )
    df["regime"] = df.apply(classify_regime, axis=1)

    return df.dropna(subset=["composite"])[CSV_COLUMNS].copy()


def export_csv(df: pd.DataFrame, output_path: Path = DATA_OUTPUT_PATH) -> None:
    """Save rounded weekly history CSV with YYYY-MM-DD dates."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    for col, digits in ROUND_DIGITS.items():
        if col in out.columns:
            out[col] = out[col].round(digits)
    out.to_csv(output_path, index_label="date", date_format="%Y-%m-%d", encoding="utf-8")


def _fmt_num(
    val: object,
    fmt: str,
    prefix: str = "",
    suffix: str = "",
    scale: float = 1.0,
) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    return f"{prefix}{float(val) / scale:{fmt}}{suffix}"


def _regime_colors(regime: str) -> tuple[str, str]:
    palette = {
        "Expansion (Risk-On)": ("#10b981", "rgba(16, 185, 129, 0.16)"),
        "Contraction (Headwind)": ("#f59e0b", "rgba(245, 158, 11, 0.16)"),
        "Stress / Risk-Off": ("#ef4444", "rgba(239, 68, 68, 0.18)"),
        "Neutral / Chop": ("#94a3b8", "rgba(148, 163, 184, 0.16)"),
    }
    return palette.get(regime, ("#94a3b8", "rgba(148, 163, 184, 0.16)"))


def build_dashboard_figure(df: pd.DataFrame) -> go.Figure:
    """Create the 3-panel synced Plotly figure with Solid/Dashed/Dotted flash zones."""
    n = len(df)
    idx_prov_start = max(0, n - PROVISIONAL_WEEKS)
    idx_flash_start = max(0, n - FLASH_WEEKS)

    final_seg = df.iloc[: idx_prov_start + 1]
    prov_seg = df.iloc[idx_prov_start : idx_flash_start + 1]
    flash_seg = df.iloc[idx_flash_start:]

    latest_date = df.index[-1]
    latest_comp = float(df["composite"].iloc[-1])

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        row_heights=[0.40, 0.30, 0.30],
        subplot_titles=(
            f"Composite Liquidity Momentum (0–100) — Latest: {latest_comp:.1f}",
            "Underlying Pillars: Impulse (50%) · Quantity (30%) · Stress Inverted (20%)",
            "US Net Liquidity & Fed Balance Sheet ($ Trillions)",
        ),
    )

    # Panel 1: Composite with Solid / Dashed / Dotted zones
    fig.add_hrect(y0=0, y1=40, fillcolor="rgba(239, 68, 68, 0.06)", line_width=0, row=1, col=1)
    fig.add_hrect(y0=60, y1=100, fillcolor="rgba(16, 185, 129, 0.06)", line_width=0, row=1, col=1)
    fig.add_hline(y=50, line_width=1, line_dash="solid", line_color="#475569", row=1, col=1)

    fig.add_trace(
        go.Scatter(
            x=final_seg.index,
            y=final_seg["composite"],
            mode="lines",
            name="Composite — Finalized",
            line=dict(color="#38bdf8", width=2.4),
            hovertemplate="%{x|%Y-%m-%d}<br>Composite (Final): %{y:.1f} / 100<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=prov_seg.index,
            y=prov_seg["composite"],
            mode="lines",
            name=f"Provisional ({PROVISIONAL_WEEKS}W)",
            line=dict(color="#38bdf8", width=2.2, dash="dash"),
            hovertemplate="%{x|%Y-%m-%d}<br>Composite (Provisional): %{y:.1f} / 100<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=flash_seg.index,
            y=flash_seg["composite"],
            mode="lines+markers",
            name=f"Flash ({FLASH_WEEKS}W)",
            line=dict(color="#7dd3fc", width=2.2, dash="dot"),
            marker=dict(size=5.5, color="#7dd3fc"),
            hovertemplate="%{x|%Y-%m-%d}<br>Composite (Flash): %{y:.1f} / 100<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_annotation(
        x=latest_date,
        y=latest_comp,
        text=f"<b>{latest_comp:.1f}</b>",
        showarrow=True,
        arrowhead=0,
        ax=26,
        ay=-18,
        font=dict(size=11, color="#f8fafc"),
        bgcolor="rgba(15, 23, 42, 0.88)",
        bordercolor="#38bdf8",
        borderwidth=1,
        borderpad=3,
        row=1,
        col=1,
    )

    # Panel 2: Three Pillar Breakdown (0-100)
    fig.add_hline(y=50, line_width=1, line_dash="dot", line_color="#475569", row=2, col=1)
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["impulse_score"],
            mode="lines",
            name="Impulse (6M ROC, 50%)",
            line=dict(color="#f59e0b", width=1.9),
            hovertemplate="%{x|%Y-%m-%d}<br>Impulse: %{y:.1f}<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["qty_score"],
            mode="lines",
            name="Quantity (Net Liq, 30%)",
            line=dict(color="#60a5fa", width=1.9),
            hovertemplate="%{x|%Y-%m-%d}<br>Quantity: %{y:.1f}<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["stress_score"],
            mode="lines",
            name="Stress (Inverted, 20%)",
            line=dict(color="#10b981", width=1.9),
            hovertemplate="%{x|%Y-%m-%d}<br>Stress (higher=looser): %{y:.1f}<extra></extra>",
        ),
        row=2,
        col=1,
    )

    # Panel 3: Raw Net Liquidity & Fed Plumbing ($T)
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["net_liquidity_bn"] / 1000.0,
            mode="lines",
            name="US Net Liquidity ($T)",
            line=dict(color="#22d3ee", width=2.2),
            hovertemplate="%{x|%Y-%m-%d}<br>Net Liquidity: $%{y:.3f}T<extra></extra>",
        ),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["fed_assets_bn"] / 1000.0,
            mode="lines",
            name="Fed Assets / WALCL ($T)",
            line=dict(color="#a78bfa", width=1.5, dash="dot"),
            hovertemplate="%{x|%Y-%m-%d}<br>WALCL: $%{y:.3f}T<extra></extra>",
        ),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["tga_bn"] / 1000.0,
            mode="lines",
            name="TGA ($T)",
            visible="legendonly",
            line=dict(color="#fbbf24", width=1.5),
            hovertemplate="%{x|%Y-%m-%d}<br>TGA: $%{y:.3f}T<extra></extra>",
        ),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["rrp_bn"] / 1000.0,
            mode="lines",
            name="ON RRP ($T)",
            visible="legendonly",
            line=dict(color="#f472b6", width=1.5),
            hovertemplate="%{x|%Y-%m-%d}<br>ON RRP: $%{y:.3f}T<extra></extra>",
        ),
        row=3,
        col=1,
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0f172a",
        plot_bgcolor="#0b1220",
        height=940,
        margin=dict(l=54, r=32, t=78, b=42),
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.035,
            xanchor="left",
            x=0.0,
            font=dict(size=11, color="#cbd5e1"),
        ),
        font=dict(
            family="Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif",
            color="#e2e8f0",
        ),
    )

    fig.update_xaxes(
        gridcolor="rgba(148, 163, 184, 0.12)",
        zeroline=False,
        showspikes=True,
        spikecolor="#64748b",
        spikethickness=1,
    )
    fig.update_xaxes(
        rangeselector=dict(
            bgcolor="#1e293b",
            activecolor="#38bdf8",
            font=dict(color="#e2e8f0", size=11),
            buttons=[
                dict(count=1, label="1Y", step="year", stepmode="backward"),
                dict(count=3, label="3Y", step="year", stepmode="backward"),
                dict(count=5, label="5Y", step="year", stepmode="backward"),
                dict(step="all", label="ALL"),
            ],
        ),
        row=1,
        col=1,
    )
    fig.update_yaxes(gridcolor="rgba(148, 163, 184, 0.12)", zeroline=False)
    fig.update_yaxes(range=[0, 100], dtick=20, title_text="Score", row=1, col=1)
    fig.update_yaxes(range=[0, 100], dtick=20, title_text="Score", row=2, col=1)
    fig.update_yaxes(title_text="$T", row=3, col=1)

    for ann in fig.layout.annotations:
        if ann.text and not ann.text.startswith("<b>"):
            ann.font.size = 13
            ann.font.color = "#cbd5e1"

    return fig


def export_html_dashboard(
    df: pd.DataFrame, output_path: Path = HTML_OUTPUT_PATH
) -> None:
    """Render and write the responsive dark-themed HTML dashboard."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    latest = df.iloc[-1]
    latest_date = df.index[-1].strftime("%Y-%m-%d")
    prev_1w_comp = (
        float(latest["composite"] - df["composite"].iloc[-2])
        if len(df) >= 2 and pd.notna(df["composite"].iloc[-2])
        else np.nan
    )
    prev_4w_comp = (
        float(latest["composite"] - df["composite"].iloc[-5])
        if len(df) >= 5 and pd.notna(df["composite"].iloc[-5])
        else np.nan
    )
    prev_1w_liq = (
        float(latest["net_liquidity_bn"] - df["net_liquidity_bn"].iloc[-2])
        if len(df) >= 2 and pd.notna(df["net_liquidity_bn"].iloc[-2])
        else np.nan
    )

    regime = str(latest["regime"])
    regime_fg, regime_bg = _regime_colors(regime)
    updated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    fig = build_dashboard_figure(df)
    chart_html = fig.to_html(
        full_html=False,
        include_plotlyjs="cdn",
        config={"displaylogo": False, "responsive": True},
    )

    kpi_comp = _fmt_num(latest["composite"], ".1f", suffix=" / 100")
    kpi_comp_1w = _fmt_num(prev_1w_comp, "+.1f")
    kpi_comp_4w = _fmt_num(prev_4w_comp, "+.1f")

    kpi_imp = _fmt_num(latest["impulse_score"], ".1f")
    kpi_qty = _fmt_num(latest["qty_score"], ".1f")
    kpi_stress = _fmt_num(latest["stress_score"], ".1f")

    kpi_net_liq = _fmt_num(latest["net_liquidity_bn"], ".3f", prefix="$", suffix="T", scale=1000.0)
    kpi_liq_1w = _fmt_num(prev_1w_liq, "+.1f", prefix="$", suffix="B")
    kpi_liq_6m = _fmt_num(latest["liq_6m_roc_pct"], "+.2f", suffix="%")

    kpi_walcl = _fmt_num(latest["fed_assets_bn"], ".2f", prefix="$", suffix="T", scale=1000.0)
    kpi_tga = _fmt_num(latest["tga_bn"], ".1f", prefix="$", suffix="B")
    kpi_rrp = _fmt_num(latest["rrp_bn"], ".1f", prefix="$", suffix="B")
    kpi_ccc = _fmt_num(latest["ccc_oas_pct"], ".2f", suffix="%")
    kpi_usd = _fmt_num(latest["broad_usd"], ".1f")
    kpi_sofr_effr = _fmt_num(latest["sofr_effr_bps"], "+.1f", suffix=" bps")

    page_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Global Liquidity Monitor</title>
  <style>
    :root {{
      --bg: #020617;
      --surface: #0f172a;
      --border: #1e293b;
      --text: #e2e8f0;
      --muted: #94a3b8;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 20px;
      background: var(--bg);
      color: var(--text);
      font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }}
    .container {{
      max-width: 1320px;
      margin: 0 auto;
    }}
    header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 14px;
      margin-bottom: 18px;
      padding-bottom: 14px;
      border-bottom: 1px solid var(--border);
    }}
    h1 {{
      margin: 0;
      font-size: 1.5rem;
      font-weight: 700;
      letter-spacing: -0.02em;
    }}
    .subtitle {{
      margin: 4px 0 0;
      font-size: 0.86rem;
      color: var(--muted);
    }}
    .header-meta {{
      display: flex;
      align-items: center;
      gap: 10px;
      flex-wrap: wrap;
    }}
    .badge {{
      display: inline-flex;
      align-items: center;
      padding: 6px 14px;
      border-radius: 999px;
      font-size: 0.84rem;
      font-weight: 600;
      color: {regime_fg};
      background: {regime_bg};
      border: 1px solid {regime_fg};
    }}
    .updated {{
      font-size: 0.78rem;
      color: var(--muted);
    }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(235px, 1fr));
      gap: 12px;
      margin-bottom: 18px;
    }}
    .card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 15px 17px;
    }}
    .card-label {{
      font-size: 0.75rem;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--muted);
      margin-bottom: 7px;
    }}
    .card-value {{
      font-size: 1.48rem;
      font-weight: 700;
      margin-bottom: 6px;
    }}
    .card-sub {{
      font-size: 0.81rem;
      color: var(--muted);
      line-height: 1.48;
    }}
    .chart-shell {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 6px;
      overflow: hidden;
    }}
    footer {{
      margin-top: 16px;
      font-size: 0.79rem;
      color: var(--muted);
      line-height: 1.55;
      border-top: 1px solid var(--border);
      padding-top: 12px;
    }}
    footer code {{
      background: #1e293b;
      color: #cbd5e1;
      padding: 1px 5px;
      border-radius: 4px;
    }}
    @media (max-width: 600px) {{
      body {{ padding: 12px; }}
      h1 {{ font-size: 1.25rem; }}
      .card-value {{ font-size: 1.3rem; }}
    }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>Global Liquidity Monitor</h1>
        <p class="subtitle">3-Pillar 0–100 Composite, Impulse &amp; US Net Liquidity — Official FRED Data (Weekly H.4.1)</p>
      </div>
      <div class="header-meta">
        <span class="badge">{html.escape(regime)}</span>
        <span class="updated">H.4.1 Date: {html.escape(latest_date)} &middot; Updated {html.escape(updated_utc)}</span>
      </div>
    </header>

    <section class="kpi-grid">
      <div class="card">
        <div class="card-label">Composite Score</div>
        <div class="card-value">{html.escape(kpi_comp)}</div>
        <div class="card-sub">1W Delta: {html.escape(kpi_comp_1w)} pts &middot; 4W Delta: {html.escape(kpi_comp_4w)} pts</div>
      </div>
      <div class="card">
        <div class="card-label">Pillar Scores (0–100)</div>
        <div class="card-value">{html.escape(kpi_imp)} <span style="font-size:0.82rem;font-weight:500;color:#94a3b8;">Impulse</span></div>
        <div class="card-sub">Impulse (50%): {html.escape(kpi_imp)} &middot; Qty (30%): {html.escape(kpi_qty)} &middot; Stress (20%): {html.escape(kpi_stress)}</div>
      </div>
      <div class="card">
        <div class="card-label">US Net Liquidity</div>
        <div class="card-value">{html.escape(kpi_net_liq)}</div>
        <div class="card-sub">1W Delta: {html.escape(kpi_liq_1w)} &middot; 6M ROC: {html.escape(kpi_liq_6m)}</div>
      </div>
      <div class="card">
        <div class="card-label">Plumbing &amp; Stress</div>
        <div class="card-value">{html.escape(kpi_walcl)} <span style="font-size:0.82rem;font-weight:500;color:#94a3b8;">WALCL</span></div>
        <div class="card-sub">TGA: {html.escape(kpi_tga)} &middot; RRP: {html.escape(kpi_rrp)}<br>CCC OAS: {html.escape(kpi_ccc)} &middot; USD: {html.escape(kpi_usd)} &middot; SOFR&minus;EFFR: {html.escape(kpi_sofr_effr)}</div>
      </div>
    </section>

    <section class="chart-shell">
      {chart_html}
    </section>

    <footer>
      <strong>Formula &amp; Methodology:</strong>
      <code>Net Liquidity = WALCL/1000 &minus; WTREGEN/1000 &minus; RRPONTSYD</code> (all normalized to Billions of USD; both <code>WALCL</code> and <code>WTREGEN</code> are reported in Millions by FRED).
      Each pillar uses a rolling <code>252W</code> percentile rank (0–100):
      <strong>Impulse (50%)</strong> = 26W % change of Net Liquidity;
      <strong>Quantity (30%)</strong> = Net Liquidity level;
      <strong>Stress (20%, inverted)</strong> = equal-weight mean of inverted <code>BAMLH0A3HYC</code> (CCC OAS), <code>SOFR &minus; DFF</code> spread, and <code>DTWEXBGS</code> (Broad USD) so higher scores mean looser conditions.
      Visual zones on Composite: solid = finalized, dashed = trailing <code>{PROVISIONAL_WEEKS}W</code> provisional window, dotted = trailing <code>{FLASH_WEEKS}W</code> flash estimate.
      Regime rules: <em>Stress / Risk-Off</em> when Stress &lt; 25; <em>Expansion (Risk-On)</em> when Composite &ge; 60; <em>Contraction (Headwind)</em> when Composite &lt; 40; otherwise <em>Neutral / Chop</em>.
    </footer>
  </div>
</body>
</html>
"""
    output_path.write_text(page_html, encoding="utf-8")


def main() -> None:
    api_key = get_api_key()
    print(f"Fetching {len(FRED_SERIES)} series from FRED (start: {OBSERVATION_START})...")

    raw_series: Dict[str, pd.Series] = {}
    with requests.Session() as session:
        for series_id in FRED_SERIES:
            s = fetch_fred_series(session, series_id, api_key)
            print(f"  {series_id:<14} {len(s):>5} observations")
            raw_series[series_id] = s

    df = build_liquidity_dataset(raw_series)
    export_csv(df, DATA_OUTPUT_PATH)
    export_html_dashboard(df, HTML_OUTPUT_PATH)

    latest = df.iloc[-1]
    latest_date = df.index[-1].strftime("%Y-%m-%d")
    print(
        f"\nDone! Latest H.4.1 date: {latest_date} | "
        f"Composite: {latest['composite']:.1f}/100 ({latest['regime']}) | "
        f"Impulse: {latest['impulse_score']:.1f} | Qty: {latest['qty_score']:.1f} | "
        f"Stress: {latest['stress_score']:.1f} | "
        f"Net Liq: ${latest['net_liquidity_bn'] / 1000.0:.3f}T"
    )
    print(f"  CSV : {DATA_OUTPUT_PATH}")
    print(f"  HTML: {HTML_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
