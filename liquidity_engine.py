"""Howell Balance-Sheet Capacity (V4) & V3 Guppy/ROC Capital Allocation Cockpit.

Models global liquidity after Michael Howell's (CrossBorder Capital) framework:
  - Shadow Monetary Base Velocity (40%): G3 Central Banks (US Net Liq + ECB USD +
      BoJ USD) + Foreign Official Treasury Custody (WMTSECL1) + Shadow Money Market
      Pool (WRMFNS). Scored on 55% 6M ROC + 45% 3M ROC percentiles.
  - Collateral Multiplier & Shadow Leverage Velocity (35%):
      Collateral Multiplier = 1 / (1 + MOVE / 100) from daily ICE BofA ^MOVE
      (falls back to 20D trading-day DGS10 realized vol when unavailable).
      Scored on 45% CM 6M ROC + 20% CM 3M ROC + 35% NFCILEVERAGE 26W chg (inv).
  - Offshore USD & Plumbing Stress Guard (25%):
      35% Broad USD 6M ROC (inv) + 25% ^MOVE level (inv) + 20% BAA10Y (inv) +
      20% NFCI (inv).

Anti-whipsaw regime confirmation:
  - Hysteresis deadbands (Expansion hold >=55, Contraction hold <45, Stress hold <25)
  - 2-week consecutive confirmation required to switch regimes, except acute Stress (<12).

Tactical watch series (BAMLH0A3HYC, SOFR, DFF, SOFRVOL) drive the live Credit Alarm
and repo-volume display without distorting the 10-year composite score.

When market prices are available (via `allocation_engine`), also renders the
V3 (Howell Liquidity + Weekly GMMA + 13W/26W ROC + Leader Rotation) Weekly Action
Ticket, interactive deposit calculator, and point-in-time backtest into `docs/index.html`.

Writes:
  - data/liquidity_history.csv
  - data/move_history.csv (via allocation_engine)
  - data/market_prices.csv (via allocation_engine)
  - data/allocation_history.csv (via allocation_engine)
  - docs/index.html
"""

from __future__ import annotations

import html
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Set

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
INFLECTION_WEEKS = 13    # 3-month inflection
DGS10_VOL_DAYS = 20      # ~1-month trading-day realized yield volatility
DGS10_VOL_MIN_PERIODS = 15

CREDIT_ALARM_CCC_OAS_PCT = 10.0
CREDIT_ALARM_SOFR_EFFR_BPS = 15.0

MAX_WEEKLY_STALE_DAYS = 14
MAX_LAGGED_WEEKLY_STALE_DAYS = 30
MAX_MONTHLY_STALE_DAYS = 65

DATA_OUTPUT_PATH = Path("data") / "liquidity_history.csv"
HTML_OUTPUT_PATH = Path("docs") / "index.html"
DOTENV_PATH = Path(".env")

# Verified FRED units & divisors to target units (Billions for balance sheets):
#   WALCL       : Millions of USD (Weekly, Wed level)  -> / 1000.0 => Billions USD
#   WDTGAL      : Millions of USD (Weekly, Wed level)  -> / 1000.0 => Billions USD
#   RRPONTSYD   : Billions of USD (Daily)              -> / 1.0    => Billions USD
#   ECBASSETSW  : Millions of EUR (Weekly)             -> / 1000.0 => Billions EUR
#   DEXUSEU     : USD per 1 EUR (Daily)                -> / 1.0
#   JPNASSETS   : 100 Millions of JPY (Monthly)        -> / 10.0   => Billions JPY
#   DEXJPUS     : JPY per 1 USD (Daily)                -> / 1.0
#   BAA10Y      : Percent (Daily, 1986-present)        -> / 1.0
#   NFCI        : Index (Weekly, 1971-present)         -> / 1.0
#   DTWEXBGS     : Index (Daily, 2006-present)          -> / 1.0
#   DGS10        : Percent (Daily, 1962-present)        -> / 1.0
#   WMTSECL1     : Millions of USD (Weekly, Wed level)  -> / 1000.0 => Billions USD
#   WRMFNS       : Billions of USD (Weekly, H.6 ~16d)   -> / 1.0    => Billions USD
#   NFCILEVERAGE : Index (Weekly, Chicago Fed Leverage) -> / 1.0
# Optional tactical watch (display / credit alarm only, NOT scored in composite):
#   BAMLH0A3HYC  : Percent (Daily, rolling ~3Y history) -> / 1.0
#   SOFR         : Percent (Daily, 2018-present)        -> / 1.0
#   DFF          : Percent (Daily, 1954-present)        -> / 1.0
#   SOFRVOL      : Billions of USD/day (Daily)          -> / 1.0
FRED_SERIES: Dict[str, tuple[str, float]] = {
    "WALCL": ("fed_assets_bn", 1000.0),
    "WDTGAL": ("tga_bn", 1000.0),
    "RRPONTSYD": ("rrp_bn", 1.0),
    "ECBASSETSW": ("ecb_assets_eur_bn", 1000.0),
    "DEXUSEU": ("eur_usd", 1.0),
    "JPNASSETS": ("boj_assets_jpy_bn", 10.0),
    "DEXJPUS": ("jpy_per_usd", 1.0),
    "WMTSECL1": ("foreign_custody_bn", 1000.0),
    "WRMFNS": ("mmf_shadow_bn", 1.0),
    "NFCILEVERAGE": ("nfci_leverage", 1.0),
    "BAA10Y": ("baa10y_pct", 1.0),
    "NFCI": ("nfci", 1.0),
    "DTWEXBGS": ("broad_usd", 1.0),
    "DGS10": ("dgs10_pct", 1.0),
    # Optional tactical watch
    "BAMLH0A3HYC": ("ccc_oas_pct", 1.0),
    "SOFR": ("sofr_pct", 1.0),
    "DFF": ("effr_pct", 1.0),
    "SOFRVOL": ("sofr_vol_bn", 1.0),
}

CORE_DAILY_WEEKLY_SERIES: Set[str] = {
    "WALCL",
    "WDTGAL",
    "RRPONTSYD",
    "ECBASSETSW",
    "DEXUSEU",
    "DEXJPUS",
    "WMTSECL1",
    "NFCILEVERAGE",
    "BAA10Y",
    "NFCI",
    "DTWEXBGS",
    "DGS10",
}
CORE_LAGGED_WEEKLY_SERIES: Set[str] = {"WRMFNS"}
CORE_MONTHLY_SERIES: Set[str] = {"JPNASSETS"}
OPTIONAL_SERIES: Set[str] = {"BAMLH0A3HYC", "SOFR", "DFF", "SOFRVOL"}

CSV_COLUMNS = [
    "fed_assets_bn",
    "tga_bn",
    "rrp_bn",
    "us_net_liq_bn",
    "ecb_usd_bn",
    "boj_usd_bn",
    "g3_liquidity_bn",
    "g3_6m_roc_pct",
    "g3_3m_roc_pct",
    "foreign_custody_bn",
    "mmf_shadow_bn",
    "shadow_monetary_base_bn",
    "smb_6m_roc_pct",
    "smb_3m_roc_pct",
    "move_index",
    "collateral_mult",
    "cm_6m_roc_pct",
    "cm_3m_roc_pct",
    "nfci_leverage",
    "nfci_lev_26w_chg",
    "baa10y_pct",
    "nfci",
    "broad_usd",
    "usd_6m_roc_pct",
    "dgs10_vol_bps",
    "ccc_oas_pct",
    "sofr_effr_bps",
    "sofr_vol_bn",
    "qty_score",
    "smb_score",
    "capacity_score",
    "plumbing_score",
    "impulse_score",
    "inflection_score",
    "stress_score",
    "composite",
    "is_provisional",
    "raw_regime",
    "regime",
    "regime_weeks",
    "regime_changed",
    "credit_alarm",
]

ROUND_DIGITS: Dict[str, int] = {
    "fed_assets_bn": 2,
    "tga_bn": 2,
    "rrp_bn": 2,
    "us_net_liq_bn": 2,
    "ecb_usd_bn": 2,
    "boj_usd_bn": 2,
    "g3_liquidity_bn": 2,
    "g3_6m_roc_pct": 3,
    "g3_3m_roc_pct": 3,
    "foreign_custody_bn": 2,
    "mmf_shadow_bn": 2,
    "shadow_monetary_base_bn": 2,
    "smb_6m_roc_pct": 3,
    "smb_3m_roc_pct": 3,
    "move_index": 2,
    "collateral_mult": 4,
    "cm_6m_roc_pct": 3,
    "cm_3m_roc_pct": 3,
    "nfci_leverage": 4,
    "nfci_lev_26w_chg": 4,
    "baa10y_pct": 3,
    "nfci": 4,
    "broad_usd": 3,
    "usd_6m_roc_pct": 3,
    "dgs10_vol_bps": 2,
    "ccc_oas_pct": 3,
    "sofr_effr_bps": 2,
    "sofr_vol_bn": 2,
    "qty_score": 2,
    "smb_score": 2,
    "capacity_score": 2,
    "plumbing_score": 2,
    "impulse_score": 2,
    "inflection_score": 2,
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


def validate_freshness(
    raw_series: Dict[str, pd.Series],
    max_weekly_stale_days: int = MAX_WEEKLY_STALE_DAYS,
    max_lagged_weekly_stale_days: int = MAX_LAGGED_WEEKLY_STALE_DAYS,
    max_monthly_stale_days: int = MAX_MONTHLY_STALE_DAYS,
) -> None:
    """Fail loudly if any core FRED series is missing or stale relative to WALCL."""
    walcl = raw_series.get("WALCL")
    if walcl is None or walcl.empty:
        raise RuntimeError("Core series 'WALCL' is missing or empty.")

    walcl_last = walcl.index.max()
    stale_errors = []

    for series_id in sorted(CORE_DAILY_WEEKLY_SERIES):
        s = raw_series.get(series_id)
        if s is None or s.empty:
            stale_errors.append(f"{series_id}: missing/empty")
            continue
        age_days = (walcl_last - s.index.max()).days
        if age_days > max_weekly_stale_days:
            stale_errors.append(
                f"{series_id}: last obs {s.index.max().date()} is {age_days}d behind WALCL ({walcl_last.date()}), limit {max_weekly_stale_days}d"
            )

    for series_id in sorted(CORE_LAGGED_WEEKLY_SERIES):
        s = raw_series.get(series_id)
        if s is None or s.empty:
            stale_errors.append(f"{series_id}: missing/empty")
            continue
        age_days = (walcl_last - s.index.max()).days
        if age_days > max_lagged_weekly_stale_days:
            stale_errors.append(
                f"{series_id}: last obs {s.index.max().date()} is {age_days}d behind WALCL ({walcl_last.date()}), limit {max_lagged_weekly_stale_days}d"
            )

    for series_id in sorted(CORE_MONTHLY_SERIES):
        s = raw_series.get(series_id)
        if s is None or s.empty:
            stale_errors.append(f"{series_id}: missing/empty")
            continue
        age_days = (walcl_last - s.index.max()).days
        if age_days > max_monthly_stale_days:
            stale_errors.append(
                f"{series_id}: last obs {s.index.max().date()} is {age_days}d behind WALCL ({walcl_last.date()}), limit {max_monthly_stale_days}d"
            )

    if stale_errors:
        raise RuntimeError("FRED freshness check failed:\n  - " + "\n  - ".join(stale_errors))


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
        less = np.sum(valid < last)
        equal = np.sum(valid == last)
        avg_rank = less + (equal + 1.0) / 2.0
        return (avg_rank / valid.size) * 100.0

    pct = s.rolling(window=window, min_periods=min_periods).apply(_rank_last, raw=True)
    return (100.0 - pct) if invert else pct


def classify_regime(row: pd.Series) -> str:
    """Classify instant weekly macro liquidity regime (raw, pre-confirmation)."""
    stress = row.get("stress_score")
    composite = row.get("composite")

    if pd.notna(stress) and (
        stress < 12.0 or (stress < 20.0 and pd.notna(composite) and composite < 50.0)
    ):
        return "Stress / Risk-Off"
    if pd.notna(composite) and composite >= 60.0:
        return "Expansion (Risk-On)"
    if pd.notna(composite) and composite < 40.0:
        return "Contraction (Headwind)"
    return "Neutral / Chop"


def classify_confirmed_regimes(df: pd.DataFrame) -> pd.DataFrame:
    """Apply hysteresis deadbands and 2-week confirmation to reduce whipsaws.

    Rules relative to current confirmed regime:
      - Stress entry: stress < 12, or (stress < 20 & composite < 50); stay while stress < 25.
      - Expansion entry: composite >= 60; stay while composite >= 55.
      - Contraction entry: composite < 40; stay while composite < 45.
      - Otherwise Neutral / Chop.
      - Requires 2 consecutive weeks in a new candidate regime to switch,
        EXCEPT acute Stress / Risk-Off (stress < 12), which flips immediately.
    """
    regimes: list[object] = []
    streaks: list[int] = []
    changed: list[bool] = []

    cur: Optional[str] = None
    cur_streak = 0
    cand: Optional[str] = None
    cand_streak = 0

    for _, row in df.iterrows():
        comp = row.get("composite")
        stress = row.get("stress_score")
        if pd.isna(comp) or pd.isna(stress):
            regimes.append(np.nan)
            streaks.append(0)
            changed.append(False)
            continue

        c = float(comp)
        st = float(stress)

        if cur is None:
            cur = classify_regime(row)
            cur_streak = 1
            cand = None
            cand_streak = 0
            regimes.append(cur)
            streaks.append(cur_streak)
            changed.append(False)
            continue

        if st < 12.0 or (st < 20.0 and c < 50.0):
            target = "Stress / Risk-Off"
        elif cur == "Stress / Risk-Off" and st < 25.0:
            target = "Stress / Risk-Off"
        elif c >= 60.0 or (cur == "Expansion (Risk-On)" and c >= 55.0):
            target = "Expansion (Risk-On)"
        elif c < 40.0 or (cur == "Contraction (Headwind)" and c < 45.0):
            target = "Contraction (Headwind)"
        else:
            target = "Neutral / Chop"

        did_change = False
        if target == cur:
            cur_streak += 1
            cand = None
            cand_streak = 0
        elif target == "Stress / Risk-Off" and st < 12.0:
            cur = target
            cur_streak = 1
            cand = None
            cand_streak = 0
            did_change = True
        else:
            if target == cand:
                cand_streak += 1
            else:
                cand = target
                cand_streak = 1
            if cand_streak >= 2:
                cur = target
                cur_streak = cand_streak
                cand = None
                cand_streak = 0
                did_change = True
            else:
                cur_streak += 1

        regimes.append(cur)
        streaks.append(cur_streak)
        changed.append(did_change)

    return pd.DataFrame(
        {
            "regime": regimes,
            "regime_weeks": streaks,
            "regime_changed": changed,
        },
        index=df.index,
    )


def build_liquidity_dataset(
    raw_series: Dict[str, pd.Series],
    check_freshness: bool = True,
    move_series: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """Align raw FRED series & ^MOVE to WALCL Wednesdays and compute Howell V4 scores."""
    if check_freshness:
        validate_freshness(raw_series)
    elif "WALCL" not in raw_series or raw_series["WALCL"].empty:
        raise ValueError("WALCL series is required and cannot be empty.")

    converted: Dict[str, pd.Series] = {}
    for series_id, (col_name, divisor) in FRED_SERIES.items():
        s = raw_series.get(series_id, pd.Series(dtype="float64"))
        converted[col_name] = s / divisor if not s.empty else pd.Series(dtype="float64")

    non_empty = [s for s in converted.values() if not s.empty]
    min_date = min(s.index.min() for s in non_empty)
    max_date = max(s.index.max() for s in non_empty)
    daily_index = pd.date_range(start=min_date, end=max_date, freq="D")

    monthly_cols = {FRED_SERIES[sid][0] for sid in CORE_MONTHLY_SERIES}
    lagged_weekly_cols = {FRED_SERIES[sid][0] for sid in CORE_LAGGED_WEEKLY_SERIES}
    daily_df = pd.DataFrame(index=daily_index)
    for col_name, s in converted.items():
        if s.empty:
            daily_df[col_name] = np.nan
            continue
        if col_name in monthly_cols:
            limit = MAX_MONTHLY_STALE_DAYS
        elif col_name in lagged_weekly_cols:
            limit = MAX_LAGGED_WEEKLY_STALE_DAYS
        else:
            limit = MAX_WEEKLY_STALE_DAYS
        daily_df[col_name] = s.reindex(daily_index).ffill(limit=limit)

    # Compute 20-day realized 10Y Treasury yield volatility on raw trading-day DGS10
    # BEFORE calendar-day ffill so weekend flat-fills do not distort volatility.
    dgs10_raw = converted.get("dgs10_pct", pd.Series(dtype="float64"))
    if not dgs10_raw.empty:
        dgs10_vol_raw = (
            dgs10_raw.diff()
            .rolling(DGS10_VOL_DAYS, min_periods=DGS10_VOL_MIN_PERIODS)
            .std()
            * np.sqrt(252.0)
            * 100.0
        )
        daily_df["dgs10_vol_bps"] = dgs10_vol_raw.reindex(daily_index).ffill(limit=MAX_WEEKLY_STALE_DAYS)
    else:
        daily_df["dgs10_vol_bps"] = np.nan

    if move_series is not None and not move_series.empty:
        mv = move_series.sort_index()
        mv = mv[~mv.index.duplicated(keep="last")]
        daily_df["move_index"] = mv.reindex(daily_index).ffill(limit=MAX_WEEKLY_STALE_DAYS)
    else:
        daily_df["move_index"] = np.nan

    walcl_dates = converted["fed_assets_bn"].index.sort_values()
    df = daily_df.reindex(walcl_dates).copy()
    df.index.name = "date"

    # Fall back seamlessly to 20D realized 10Y yield volatility wherever ^MOVE is absent
    df["move_index"] = df["move_index"].fillna(df["dgs10_vol_bps"])

    # Central Bank Balance Sheets & Howell Shadow Monetary Base (Billions of USD)
    df["us_net_liq_bn"] = df["fed_assets_bn"] - df["tga_bn"] - df["rrp_bn"]
    df["ecb_usd_bn"] = df["ecb_assets_eur_bn"] * df["eur_usd"]
    df["boj_usd_bn"] = df["boj_assets_jpy_bn"] / df["jpy_per_usd"]
    df["g3_liquidity_bn"] = df["us_net_liq_bn"] + df["ecb_usd_bn"] + df["boj_usd_bn"]
    df["shadow_monetary_base_bn"] = (
        df["g3_liquidity_bn"] + df["foreign_custody_bn"] + df["mmf_shadow_bn"]
    )

    # Rates of change & collateral multiplier
    df["g3_6m_roc_pct"] = df["g3_liquidity_bn"].pct_change(MOMENTUM_WEEKS) * 100.0
    df["g3_3m_roc_pct"] = df["g3_liquidity_bn"].pct_change(INFLECTION_WEEKS) * 100.0
    df["smb_6m_roc_pct"] = df["shadow_monetary_base_bn"].pct_change(MOMENTUM_WEEKS) * 100.0
    df["smb_3m_roc_pct"] = df["shadow_monetary_base_bn"].pct_change(INFLECTION_WEEKS) * 100.0
    df["usd_6m_roc_pct"] = df["broad_usd"].pct_change(MOMENTUM_WEEKS) * 100.0
    df["collateral_mult"] = 1.0 / (1.0 + df["move_index"] / 100.0)
    df["cm_6m_roc_pct"] = df["collateral_mult"].pct_change(MOMENTUM_WEEKS) * 100.0
    df["cm_3m_roc_pct"] = df["collateral_mult"].pct_change(INFLECTION_WEEKS) * 100.0
    df["nfci_lev_26w_chg"] = df["nfci_leverage"] - df["nfci_leverage"].shift(MOMENTUM_WEEKS)
    df["sofr_effr_bps"] = (df["sofr_pct"] - df["effr_pct"]) * 100.0

    # Legacy Quantity (retained in CSV for reference only)
    df["qty_score"] = rolling_percentile_rank(
        df["g3_liquidity_bn"], window=ROLLING_PCT_WEEKS, min_periods=MIN_PCT_PERIODS, invert=False
    )

    # Howell Pillar 1 (40%): Shadow Monetary Base Velocity (55% 6M ROC + 45% 3M ROC)
    s_smb6 = rolling_percentile_rank(
        df["smb_6m_roc_pct"], window=ROLLING_PCT_WEEKS, min_periods=MIN_PCT_PERIODS, invert=False
    )
    s_smb3 = rolling_percentile_rank(
        df["smb_3m_roc_pct"], window=ROLLING_PCT_WEEKS, min_periods=MIN_PCT_PERIODS, invert=False
    )
    df["smb_score"] = 0.55 * s_smb6 + 0.45 * s_smb3

    # Howell Pillar 2 (35%): Collateral Multiplier & Shadow Leverage Velocity
    s_cm6 = rolling_percentile_rank(
        df["cm_6m_roc_pct"], window=ROLLING_PCT_WEEKS, min_periods=MIN_PCT_PERIODS, invert=False
    )
    s_cm3 = rolling_percentile_rank(
        df["cm_3m_roc_pct"], window=ROLLING_PCT_WEEKS, min_periods=MIN_PCT_PERIODS, invert=False
    )
    s_lev_chg = rolling_percentile_rank(
        df["nfci_lev_26w_chg"], window=ROLLING_PCT_WEEKS, min_periods=MIN_PCT_PERIODS, invert=True
    )
    df["capacity_score"] = 0.45 * s_cm6 + 0.20 * s_cm3 + 0.35 * s_lev_chg

    # Howell Pillar 3 (25%): Offshore USD & Plumbing Stress Guard (inverted: higher = looser)
    s_usd_roc = rolling_percentile_rank(
        df["usd_6m_roc_pct"], window=ROLLING_PCT_WEEKS, min_periods=MIN_PCT_PERIODS, invert=True
    )
    s_move_lvl = rolling_percentile_rank(
        df["move_index"], window=ROLLING_PCT_WEEKS, min_periods=MIN_PCT_PERIODS, invert=True
    )
    s_baa = rolling_percentile_rank(
        df["baa10y_pct"], window=ROLLING_PCT_WEEKS, min_periods=MIN_PCT_PERIODS, invert=True
    )
    s_nfci = rolling_percentile_rank(
        df["nfci"], window=ROLLING_PCT_WEEKS, min_periods=MIN_PCT_PERIODS, invert=True
    )
    df["plumbing_score"] = (
        0.35 * s_usd_roc + 0.25 * s_move_lvl + 0.20 * s_baa + 0.20 * s_nfci
    )

    # Backwards-compatible aliases consumed by allocation_engine & regime classifier
    df["impulse_score"] = df["smb_score"]
    df["inflection_score"] = 0.60 * s_smb3 + 0.40 * s_cm3
    df["stress_score"] = df["plumbing_score"]

    # Howell Balance-Sheet Capacity Composite (0-100)
    df["composite"] = (
        0.40 * df["smb_score"]
        + 0.35 * df["capacity_score"]
        + 0.25 * df["plumbing_score"]
    )

    # Honest provisional flag strictly for actual BOJ monthly reporting lag
    boj_last = raw_series["JPNASSETS"].index.max() if "JPNASSETS" in raw_series and not raw_series["JPNASSETS"].empty else pd.NaT
    if pd.notna(boj_last):
        df["is_provisional"] = df.index > boj_last
    else:
        df["is_provisional"] = False

    # Live tactical credit alarm (missing optional series treated as False)
    df["credit_alarm"] = (
        (df["ccc_oas_pct"].fillna(-np.inf) >= CREDIT_ALARM_CCC_OAS_PCT)
        | (df["sofr_effr_bps"].fillna(-np.inf) >= CREDIT_ALARM_SOFR_EFFR_BPS)
    ).astype(bool)

    valid = df.dropna(subset=["composite"]).copy()
    if valid.empty:
        for col in ("raw_regime", "regime", "regime_weeks", "regime_changed"):
            valid[col] = pd.Series(dtype="object")
        return valid[CSV_COLUMNS].copy()

    valid["raw_regime"] = valid.apply(classify_regime, axis=1)
    confirmed = classify_confirmed_regimes(valid)
    valid["regime"] = confirmed["regime"]
    valid["regime_weeks"] = confirmed["regime_weeks"].astype(int)
    valid["regime_changed"] = confirmed["regime_changed"].astype(bool)

    return valid[CSV_COLUMNS].copy()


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
    """Create the 3-panel synced Plotly figure with honest BOJ-lag provisional styling."""
    final_mask = ~df["is_provisional"].astype(bool)
    final_df = df.loc[final_mask]
    prov_df = df.loc[~final_mask]

    latest_date = df.index[-1]
    latest_comp = float(df["composite"].iloc[-1])

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        row_heights=[0.40, 0.30, 0.30],
        subplot_titles=(
            f"Howell Balance-Sheet Capacity Composite (0–100) — Latest: {latest_comp:.1f}",
            "Howell 3 Pillars: Shadow Monetary Base (40%) · Collateral Mult & Leverage (35%) · Plumbing (25%)",
            "Shadow Monetary Base & Balance-Sheet Funding Pools ($ Trillions)",
        ),
    )

    # Panel 1: Composite — solid finalized, dashed strictly for BOJ monthly lag
    fig.add_hrect(y0=0, y1=40, fillcolor="rgba(239, 68, 68, 0.06)", line_width=0, row=1, col=1)
    fig.add_hrect(y0=60, y1=100, fillcolor="rgba(16, 185, 129, 0.06)", line_width=0, row=1, col=1)
    fig.add_hline(y=50, line_width=1, line_dash="solid", line_color="#475569", row=1, col=1)

    fig.add_trace(
        go.Scatter(
            x=final_df.index,
            y=final_df["composite"],
            mode="lines",
            name="Composite — Finalized Howell",
            line=dict(color="#38bdf8", width=2.4),
            hovertemplate="%{x|%Y-%m-%d}<br>Howell Composite: %{y:.1f} / 100<extra></extra>",
        ),
        row=1,
        col=1,
    )
    if not prov_df.empty:
        # Overlap last finalized point so the dashed line connects seamlessly
        if not final_df.empty:
            prov_plot = pd.concat([final_df.iloc[[-1]], prov_df])
        else:
            prov_plot = prov_df
        fig.add_trace(
            go.Scatter(
                x=prov_plot.index,
                y=prov_plot["composite"],
                mode="lines+markers",
                name="Provisional (BOJ monthly lag)",
                line=dict(color="#7dd3fc", width=2.2, dash="dash"),
                marker=dict(size=5.0, color="#7dd3fc"),
                hovertemplate="%{x|%Y-%m-%d}<br>Howell Composite (BOJ lag): %{y:.1f} / 100<extra></extra>",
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

    # Panel 2: Howell Three Pillar Breakdown (0-100)
    fig.add_hline(y=50, line_width=1, line_dash="dot", line_color="#475569", row=2, col=1)
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["smb_score"] if "smb_score" in df.columns else df["impulse_score"],
            mode="lines",
            name="Shadow Monetary Base Velocity (40%)",
            line=dict(color="#f59e0b", width=1.9),
            hovertemplate="%{x|%Y-%m-%d}<br>SMB Velocity: %{y:.1f}<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["capacity_score"] if "capacity_score" in df.columns else df["inflection_score"],
            mode="lines",
            name="Collateral Mult & Shadow Leverage (35%)",
            line=dict(color="#60a5fa", width=1.9),
            hovertemplate="%{x|%Y-%m-%d}<br>Collateral & Lev: %{y:.1f}<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["plumbing_score"] if "plumbing_score" in df.columns else df["stress_score"],
            mode="lines",
            name="Offshore USD & Plumbing Guard (25%)",
            line=dict(color="#10b981", width=1.9),
            hovertemplate="%{x|%Y-%m-%d}<br>Plumbing Guard: %{y:.1f}<extra></extra>",
        ),
        row=2,
        col=1,
    )

    # Panel 3: Shadow Monetary Base & Balance-Sheet Funding Pools ($T)
    if "shadow_monetary_base_bn" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["shadow_monetary_base_bn"] / 1000.0,
                mode="lines",
                name="Shadow Monetary Base ($T)",
                line=dict(color="#22d3ee", width=2.3),
                hovertemplate="%{x|%Y-%m-%d}<br>Shadow Monetary Base: $%{y:.3f}T<extra></extra>",
            ),
            row=3,
            col=1,
        )
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["g3_liquidity_bn"] / 1000.0,
            mode="lines",
            name="G3 Central Banks ($T)",
            line=dict(color="#a78bfa", width=1.9),
            hovertemplate="%{x|%Y-%m-%d}<br>G3 Central Banks: $%{y:.3f}T<extra></extra>",
        ),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["us_net_liq_bn"] / 1000.0,
            mode="lines",
            name="US Net Liquidity ($T)",
            visible="legendonly",
            line=dict(color="#818cf8", width=1.6),
            hovertemplate="%{x|%Y-%m-%d}<br>US Net Liq: $%{y:.3f}T<extra></extra>",
        ),
        row=3,
        col=1,
    )
    if "foreign_custody_bn" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["foreign_custody_bn"] / 1000.0,
                mode="lines",
                name="Foreign Custody / WMTSECL1 ($T)",
                visible="legendonly",
                line=dict(color="#fb923c", width=1.6),
                hovertemplate="%{x|%Y-%m-%d}<br>Foreign Custody: $%{y:.3f}T<extra></extra>",
            ),
            row=3,
            col=1,
        )
    if "mmf_shadow_bn" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["mmf_shadow_bn"] / 1000.0,
                mode="lines",
                name="Shadow MMF Pool / WRMFNS ($T)",
                visible="legendonly",
                line=dict(color="#facc15", width=1.6),
                hovertemplate="%{x|%Y-%m-%d}<br>Shadow MMFs: $%{y:.3f}T<extra></extra>",
            ),
            row=3,
            col=1,
        )
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["ecb_usd_bn"] / 1000.0,
            mode="lines",
            name="ECB Assets ($T)",
            visible="legendonly",
            line=dict(color="#34d399", width=1.6),
            hovertemplate="%{x|%Y-%m-%d}<br>ECB USD: $%{y:.3f}T<extra></extra>",
        ),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["boj_usd_bn"] / 1000.0,
            mode="lines",
            name="BOJ Assets ($T)",
            visible="legendonly",
            line=dict(color="#f472b6", width=1.6),
            hovertemplate="%{x|%Y-%m-%d}<br>BOJ USD: $%{y:.3f}T<extra></extra>",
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


def _render_action_and_calculator_section(allocation_bundle: Dict[str, Any]) -> tuple[str, str]:
    """Build Section 1 HTML (Weekly Action Ticket + Deposit Split Calculator) and JS."""
    ticket = allocation_bundle["ticket"]
    level = ticket["action_level"]
    if level == "alert":
        banner_fg, banner_bg, banner_border = "#fca5a5", "rgba(239, 68, 68, 0.14)", "#ef4444"
    elif level == "deploy":
        banner_fg, banner_bg, banner_border = "#6ee7b7", "rgba(16, 185, 129, 0.14)", "#10b981"
    else:
        banner_fg, banner_bg, banner_border = "#bae6fd", "rgba(56, 189, 248, 0.12)", "#38bdf8"

    credit_alarm = bool(ticket["credit_alarm"])
    inflection_rescued = bool(ticket.get("inflection_rescued", False))
    checked_attr = " checked" if credit_alarm else ""
    alarm_note = ""
    if ticket["credit_alarm_reasons"]:
        reasons = "; ".join(html.escape(r) for r in ticket["credit_alarm_reasons"])
        alarm_note = f'<div class="alarm-note">Active Credit Alarm triggers: {reasons}.</div>'
    rescue_note = ""
    if inflection_rescued:
        rescue_note = (
            '<div class="rescue-note">'
            '<span class="pill pill-green">Inflection Rescue</span> '
            '3M G3 liquidity surged &ge;70th percentile &mdash; upgraded Stress / Risk-Off to Neutral / Chop early.'
            '</div>'
        )

    rows_html = []
    js_assets = []
    for asset in ticket["assets"]:
        ticker = asset["ticker"]
        safe_id = ticker.lower().replace("-", "_")
        price_str = _fmt_num(asset["price"], ",.2f", prefix="$")
        go_pct = asset.get("gmma_order_pct")
        sp_pct = asset.get("gmma_spread_pct")
        r13 = asset.get("roc_13w_pct")
        r26 = asset.get("roc_26w_pct")
        mult_pct = asset.get("trend_mult_pct")
        tgt_pct = asset["target_weight"] * 100.0
        active_w = asset["caution_weight"] if credit_alarm else asset["target_weight"]

        tlabel = asset["trend_label"]
        if tlabel in ("Full Bull", "Bullish"):
            tpill_cls = "pill-green"
        elif tlabel in ("Mixed / Turning", "Weakening"):
            tpill_cls = "pill-amber"
        elif tlabel == "Bearish":
            tpill_cls = "pill-red"
        else:
            tpill_cls = "pill-muted"

        if ticker == "SHY":
            detail_html = f"13W: {html.escape(_fmt_num(r13, '+.1f', suffix='%'))}<div class=\"cell-sub\">26W: {html.escape(_fmt_num(r26, '+.1f', suffix='%'))}</div>"
            scale_html = "&mdash;"
        else:
            go_str = _fmt_num(go_pct, ".0f", suffix="%")
            sp_str = _fmt_num(sp_pct, "+.1f", suffix="%")
            r13_str = _fmt_num(r13, "+.1f", suffix="%")
            r26_str = _fmt_num(r26, "+.1f", suffix="%")
            detail_html = (
                f"GMMA {html.escape(go_str)} ({html.escape(sp_str)})"
                f"<div class=\"cell-sub\">ROC 13W {html.escape(r13_str)} &middot; 26W {html.escape(r26_str)}</div>"
            )
            scale_html = html.escape(_fmt_num(mult_pct, ".0f", suffix="%"))

        rows_html.append(
            f"""<tr>
              <td><strong>{html.escape(asset['label'])}</strong><div class="cell-sub">{html.escape(asset['role'])}</div></td>
              <td><code>{html.escape(ticker)}</code></td>
              <td class="num">{html.escape(price_str)}</td>
              <td><span class="pill {tpill_cls}">{html.escape(tlabel)}</span></td>
              <td class="num">{detail_html}</td>
              <td class="num">{scale_html}</td>
              <td class="num">{tgt_pct:.1f}%</td>
              <td class="num highlight-cell"><span id="alloc-pct-{safe_id}">{active_w * 100.0:.1f}%</span><div class="cell-sub" id="alloc-usd-{safe_id}">${active_w * 1000.0:,.0f}</div></td>
              <td class="note-cell">{html.escape(asset['action_note'])}</td>
            </tr>"""
        )
        js_assets.append(
            {
                "id": safe_id,
                "target": round(float(asset["target_weight"]), 6),
                "caution": round(float(asset["caution_weight"]), 6),
            }
        )

    section_html = f"""
    <section class="panel-section">
      <div class="section-head">
        <div>
          <h2>1. Weekly Allocation Action Ticket</h2>
          <p class="section-sub">V3 Macro Liquidity + Weekly Guppy Ribbon (GMMA) + 13W/26W ROC Momentum &middot; Active Drawdown-First Allocation (10% Drift Band)</p>
        </div>
        <div class="calc-controls">
          <label class="deposit-label" for="deposit-input">Weekly New Cash ($)</label>
          <input id="deposit-input" type="number" min="0" step="50" value="1000" inputmode="decimal" />
          <label class="toggle-label">
            <input id="caution-toggle" type="checkbox"{checked_attr} />
            Apply Credit Alarm extra caution
          </label>
        </div>
      </div>

      <div class="action-banner" style="color:{banner_fg};background:{banner_bg};border-color:{banner_border};">
        <div class="action-headline">{html.escape(ticket['action_headline'])}</div>
        <div class="action-body">{html.escape(ticket['action_summary'])}</div>
        {rescue_note}
        {alarm_note}
      </div>

      <div class="table-wrap">
        <table class="data-table">
          <thead>
            <tr>
              <th>Bucket</th>
              <th>Ticker</th>
              <th class="num">Price</th>
              <th>Guppy + ROC Signal</th>
              <th class="num">Trend / ROC Detail</th>
              <th class="num">Trend Scale</th>
              <th class="num">Target Portfolio</th>
              <th class="num">This Week's Cash</th>
              <th>Action Note</th>
            </tr>
          </thead>
          <tbody>
            {''.join(rows_html)}
          </tbody>
        </table>
      </div>
      <div class="calc-foot" id="calc-summary">Total allocated: $1,000 (100.0%)</div>
    </section>
    """

    assets_json = json.dumps(js_assets).replace("</", "<\\/")
    script_html = f"""
    <script>
      (function() {{
        const ASSETS = {assets_json};
        const input = document.getElementById("deposit-input");
        const toggle = document.getElementById("caution-toggle");
        const summary = document.getElementById("calc-summary");
        if (!input || !toggle) return;

        function fmtUsd(val) {{
          return "$" + val.toLocaleString("en-US", {{ minimumFractionDigits: 0, maximumFractionDigits: 0 }});
        }}

        function update() {{
          const raw = parseFloat(input.value);
          const amt = (Number.isFinite(raw) && raw >= 0) ? raw : 0;
          const useCaution = toggle.checked;
          let sumPct = 0;
          let sumUsd = 0;
          ASSETS.forEach(function(a) {{
            const w = useCaution ? a.caution : a.target;
            const usd = amt * w;
            sumPct += w * 100;
            sumUsd += usd;
            const pctEl = document.getElementById("alloc-pct-" + a.id);
            const usdEl = document.getElementById("alloc-usd-" + a.id);
            if (pctEl) pctEl.textContent = (w * 100).toFixed(1) + "%";
            if (usdEl) usdEl.textContent = fmtUsd(usd);
          }});
          if (summary) {{
            const modeLabel = useCaution ? "Credit-Alarm Extra Caution Split" : "Standard V3 Target Split";
            summary.textContent = modeLabel + " · Total allocated: " + fmtUsd(sumUsd) + " (" + sumPct.toFixed(1) + "%)";
          }}
        }}

        input.addEventListener("input", update);
        toggle.addEventListener("change", update);
        update();
      }})();
    </script>
    """
    return section_html, script_html


def _render_backtest_section(allocation_bundle: Dict[str, Any]) -> str:
    """Build Section 3 HTML: 10-Year Point-in-Time Backtest, Model Proof & Return Matrix."""
    import allocation_engine as ae

    bt = allocation_bundle["backtest"]
    dyn = bt["dynamic"]
    sta = bt["static"]
    dca_s = bt["dca_static"]
    dca_a = bt["dca_active"]
    cost_bps = bt.get("cost_bps", ae.TRADING_COST_BPS)

    bt_fig = ae.build_backtest_figure(bt)
    bt_chart_html = bt_fig.to_html(
        full_html=False,
        include_plotlyjs=False,
        config={"displaylogo": False, "responsive": True},
    )

    comp_rows = []
    for idx, row in enumerate(bt.get("model_comparison", [])):
        row_cls = ' class="winner-row"' if idx == 0 else ""
        badge_html = ' <span class="pill pill-green">Winner</span>' if idx == 0 else ""
        comp_rows.append(
            f"""<tr{row_cls}>
              <td><strong>{html.escape(row['name'])}</strong>{badge_html}</td>
              <td class="num">{row['cagr_pct']:.1f}%</td>
              <td class="num">{row['max_dd_pct']:.1f}%</td>
              <td class="num"><strong>{row['calmar']:.2f}</strong></td>
              <td class="num">{row['sharpe']:.2f}</td>
              <td class="num">{row['sortino']:.2f}</td>
              <td class="num">{row['ulcer_index']:.2f}</td>
              <td class="num">{row['rebal_events']}</td>
            </tr>"""
        )

    matrix_rows = []
    for row in bt["regime_matrix"]:
        cells = []
        for ticker in ae.ASSET_TICKERS:
            stat = row["assets"].get(ticker, {})
            mean = stat.get("mean")
            p10 = stat.get("p10")
            if mean is None:
                cells.append('<td class="num">N/A</td>')
            else:
                cls = "ret-pos" if mean >= 3.0 else ("ret-neg" if mean < 0.5 else "ret-flat")
                p10_str = f"p10 {p10:+.1f}%" if p10 is not None else ""
                cells.append(
                    f'<td class="num {cls}"><strong>{mean:+.1f}%</strong><div class="cell-sub">{html.escape(p10_str)}</div></td>'
                )
        rfg, _ = _regime_colors(row["regime"])
        matrix_rows.append(
            f"""<tr>
              <td><span class="regime-dot" style="background:{rfg};"></span><strong>{html.escape(row['regime'])}</strong></td>
              <td class="num">{row['count']}</td>
              {''.join(cells)}
            </tr>"""
        )

    asset_headers = "".join(
        f'<th class="num">{html.escape(ae.ASSET_CONFIG[t]["label"])}<div class="cell-sub">{html.escape(t)}</div></th>'
        for t in ae.ASSET_TICKERS
    )

    return f"""
    <section class="panel-section">
      <div class="section-head">
        <div>
          <h2>3. 10-Year Point-in-Time Historical Proof</h2>
          <p class="section-sub">{html.escape(bt['start_date'])} to {html.escape(bt['end_date'])} ({bt['weeks']} weeks) · Signal Wed &rarr; Execute Fri Close · net of {cost_bps:.0f} bps trading cost</p>
        </div>
      </div>

      <div class="kpi-grid">
        <div class="card">
          <div class="card-label">V3 Liquidity + Guppy + ROC</div>
          <div class="card-value">{dyn['cagr_pct']:.1f}% <span class="unit-sm">CAGR</span></div>
          <div class="card-sub">Max DD: <strong>{dyn['max_dd_pct']:.1f}%</strong> &middot; Calmar: <strong>{dyn['calmar']:.2f}</strong><br>Sharpe: {dyn['sharpe']:.2f} &middot; Sortino: {dyn['sortino']:.2f} &middot; Rebalances: {dyn['rebal_events']}</div>
        </div>
        <div class="card">
          <div class="card-label">Static Benchmark (10% Drift)</div>
          <div class="card-value">{sta['cagr_pct']:.1f}% <span class="unit-sm">CAGR</span></div>
          <div class="card-sub">Max DD: <strong>{sta['max_dd_pct']:.1f}%</strong> &middot; Calmar: <strong>{sta['calmar']:.2f}</strong><br>Sharpe: {sta['sharpe']:.2f} &middot; Sortino: {sta['sortino']:.2f} &middot; Rebalances: {sta['rebal_events']}</div>
        </div>
        <div class="card">
          <div class="card-label">Active Weekly DCA ($1k/wk)</div>
          <div class="card-value">${dca_a['ending_value']:,.0f}</div>
          <div class="card-sub">Return: <strong>{dca_a['total_return_pct']:+.1f}%</strong> on ${dca_a['total_contributed']:,.0f}<br>Max DD: {dca_a['max_dd_pct']:.1f}% &middot; {dca_a['rebal_events']} active rebalances</div>
        </div>
        <div class="card">
          <div class="card-label">Static Weekly DCA ($1k/wk)</div>
          <div class="card-value">${dca_s['ending_value']:,.0f}</div>
          <div class="card-sub">Return: <strong>{dca_s['total_return_pct']:+.1f}%</strong> on ${dca_s['total_contributed']:,.0f}<br>Max DD: {dca_s['max_dd_pct']:.1f}% &middot; Always buys fixed weights</div>
        </div>
      </div>

      <div class="chart-shell" style="margin-bottom:18px;">
        {bt_chart_html}
      </div>

      <h3 class="sub-heading">Strategy Ablation: Why Liquidity + Guppy + ROC?</h3>
      <div class="table-wrap" style="margin-bottom:18px;">
        <table class="data-table">
          <thead>
            <tr>
              <th>Strategy</th>
              <th class="num">CAGR</th>
              <th class="num">Max DD</th>
              <th class="num">Calmar</th>
              <th class="num">Sharpe</th>
              <th class="num">Sortino</th>
              <th class="num">Ulcer</th>
              <th class="num">Rebalances</th>
            </tr>
          </thead>
          <tbody>
            {''.join(comp_rows)}
          </tbody>
        </table>
      </div>

      <h3 class="sub-heading">13-Week Forward Return Matrix by Confirmed Regime (Mean &amp; 10th-Percentile Tail)</h3>
      <div class="table-wrap">
        <table class="data-table">
          <thead>
            <tr>
              <th>Confirmed Regime</th>
              <th class="num">Weeks</th>
              {asset_headers}
            </tr>
          </thead>
          <tbody>
            {''.join(matrix_rows)}
          </tbody>
        </table>
      </div>
    </section>
    """


def export_html_dashboard(
    df: pd.DataFrame,
    output_path: Path = HTML_OUTPUT_PATH,
    boj_last_date: str = "N/A",
    allocation_bundle: Optional[Dict[str, Any]] = None,
) -> None:
    """Render and write the responsive dark-themed Allocation Cockpit HTML dashboard."""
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

    regime = str(latest["regime"])
    regime_weeks = int(latest["regime_weeks"]) if "regime_weeks" in df.columns and pd.notna(latest["regime_weeks"]) else 1
    credit_alarm = bool(latest["credit_alarm"]) if "credit_alarm" in df.columns and pd.notna(latest["credit_alarm"]) else False
    regime_fg, regime_bg = _regime_colors(regime)
    updated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    prov_count = int(df["is_provisional"].sum())

    fig = build_dashboard_figure(df)
    chart_html = fig.to_html(
        full_html=False,
        include_plotlyjs="cdn",
        config={"displaylogo": False, "responsive": True},
    )

    kpi_comp = _fmt_num(latest["composite"], ".1f", suffix=" / 100")
    kpi_comp_1w = _fmt_num(prev_1w_comp, "+.1f")
    kpi_comp_4w = _fmt_num(prev_4w_comp, "+.1f")

    kpi_smb_score = _fmt_num(latest.get("smb_score", latest.get("impulse_score")), ".1f")
    kpi_cap_score = _fmt_num(latest.get("capacity_score", latest.get("inflection_score")), ".1f")
    kpi_plumb_score = _fmt_num(latest.get("plumbing_score", latest.get("stress_score")), ".1f")
    kpi_inf = _fmt_num(latest.get("inflection_score"), ".1f")

    kpi_smb = _fmt_num(latest.get("shadow_monetary_base_bn"), ".2f", prefix="$", suffix="T", scale=1000.0)
    kpi_g3 = _fmt_num(latest["g3_liquidity_bn"], ".2f", prefix="$", suffix="T", scale=1000.0)
    kpi_cust = _fmt_num(latest.get("foreign_custody_bn"), ".2f", prefix="$", suffix="T", scale=1000.0)
    kpi_mmf = _fmt_num(latest.get("mmf_shadow_bn"), ".2f", prefix="$", suffix="T", scale=1000.0)
    kpi_smb_6m = _fmt_num(latest.get("smb_6m_roc_pct", latest.get("g3_6m_roc_pct")), "+.2f", suffix="%")
    kpi_smb_3m = _fmt_num(latest.get("smb_3m_roc_pct", latest.get("g3_3m_roc_pct")), "+.2f", suffix="%")

    kpi_move = _fmt_num(latest.get("move_index"), ".1f")
    kpi_cm_6m = _fmt_num(latest.get("cm_6m_roc_pct"), "+.1f", suffix="%")
    kpi_sofr_vol = _fmt_num(latest.get("sofr_vol_bn"), ".2f", prefix="$", suffix="T/d", scale=1000.0)
    kpi_ccc = _fmt_num(latest["ccc_oas_pct"], ".2f", suffix="%")
    kpi_sofr_effr = _fmt_num(latest["sofr_effr_bps"], "+.1f", suffix=" bps")

    ccc_style = ' style="color:#fca5a5;font-weight:700;"' if (pd.notna(latest["ccc_oas_pct"]) and float(latest["ccc_oas_pct"]) >= CREDIT_ALARM_CCC_OAS_PCT) else ""
    alarm_badge = (
        '<span class="badge badge-alarm">CREDIT ALARM ACTIVE</span>'
        if credit_alarm
        else '<span class="badge badge-ok">Credit Normal</span>'
    )

    market_meta = ""
    action_html = ""
    action_js = ""
    backtest_html = ""
    if allocation_bundle is not None:
        action_html, action_js = _render_action_and_calculator_section(allocation_bundle)
        backtest_html = _render_backtest_section(allocation_bundle)
        note = allocation_bundle.get("data_source_note", "")
        if note:
            market_meta = f" &middot; Market: {html.escape(note)}"

    page_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Global Liquidity &amp; Capital Allocation Cockpit</title>
  <style>
    :root {{
      --bg: #020617;
      --surface: #0f172a;
      --surface-2: #111c32;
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
      margin-bottom: 20px;
      padding-bottom: 14px;
      border-bottom: 1px solid var(--border);
    }}
    h1 {{
      margin: 0;
      font-size: 1.52rem;
      font-weight: 700;
      letter-spacing: -0.02em;
    }}
    h2 {{
      margin: 0;
      font-size: 1.12rem;
      font-weight: 700;
      letter-spacing: -0.01em;
    }}
    .sub-heading {{
      margin: 10px 0 10px;
      font-size: 0.92rem;
      font-weight: 600;
      color: #cbd5e1;
    }}
    .subtitle, .section-sub {{
      margin: 4px 0 0;
      font-size: 0.84rem;
      color: var(--muted);
    }}
    .header-meta {{
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
    }}
    .badge {{
      display: inline-flex;
      align-items: center;
      padding: 5px 12px;
      border-radius: 999px;
      font-size: 0.8rem;
      font-weight: 600;
      color: {regime_fg};
      background: {regime_bg};
      border: 1px solid {regime_fg};
    }}
    .badge-alarm {{
      color: #fca5a5;
      background: rgba(239, 68, 68, 0.2);
      border-color: #ef4444;
    }}
    .badge-ok {{
      color: #6ee7b7;
      background: rgba(16, 185, 129, 0.14);
      border-color: rgba(16, 185, 129, 0.6);
    }}
    .updated {{
      font-size: 0.77rem;
      color: var(--muted);
    }}
    .panel-section {{
      margin-bottom: 24px;
    }}
    .section-head {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: flex-end;
      gap: 12px;
      margin-bottom: 12px;
    }}
    .calc-controls {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 12px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 9px 13px;
    }}
    .deposit-label {{
      font-size: 0.8rem;
      color: var(--muted);
      font-weight: 600;
    }}
    #deposit-input {{
      width: 112px;
      padding: 6px 9px;
      border-radius: 7px;
      border: 1px solid #334155;
      background: #020617;
      color: #f8fafc;
      font-size: 0.92rem;
      font-weight: 600;
    }}
    .toggle-label {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      font-size: 0.8rem;
      color: #cbd5e1;
      cursor: pointer;
    }}
    .action-banner {{
      border: 1px solid;
      border-radius: 12px;
      padding: 14px 16px;
      margin-bottom: 12px;
    }}
    .action-headline {{
      font-size: 0.98rem;
      font-weight: 700;
      margin-bottom: 4px;
    }}
    .action-body {{
      font-size: 0.86rem;
      color: #e2e8f0;
      line-height: 1.48;
    }}
    .alarm-note {{
      margin-top: 6px;
      font-size: 0.8rem;
      font-weight: 600;
      color: #fca5a5;
    }}
    .rescue-note {{
      margin-top: 7px;
      font-size: 0.8rem;
      color: #a7f3d0;
    }}
    .winner-row td {{
      background: rgba(56, 189, 248, 0.08);
    }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(235px, 1fr));
      gap: 12px;
      margin-bottom: 16px;
    }}
    .card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 15px 17px;
    }}
    .card-label {{
      font-size: 0.74rem;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--muted);
      margin-bottom: 7px;
    }}
    .card-value {{
      font-size: 1.44rem;
      font-weight: 700;
      margin-bottom: 6px;
    }}
    .unit-sm {{
      font-size: 0.82rem;
      font-weight: 500;
      color: var(--muted);
    }}
    .card-sub {{
      font-size: 0.8rem;
      color: var(--muted);
      line-height: 1.48;
    }}
    .table-wrap {{
      overflow-x: auto;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
    }}
    .data-table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.84rem;
    }}
    .data-table th {{
      text-align: left;
      padding: 10px 12px;
      background: var(--surface-2);
      color: var(--muted);
      font-size: 0.74rem;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      border-bottom: 1px solid var(--border);
      white-space: nowrap;
    }}
    .data-table td {{
      padding: 10px 12px;
      border-bottom: 1px solid var(--border);
      vertical-align: middle;
    }}
    .data-table tbody tr:last-child td {{
      border-bottom: none;
    }}
    .data-table th.num, .data-table td.num {{
      text-align: right;
      white-space: nowrap;
    }}
    .cell-sub {{
      font-size: 0.74rem;
      color: var(--muted);
      margin-top: 2px;
    }}
    .note-cell {{
      font-size: 0.8rem;
      color: #cbd5e1;
      min-width: 190px;
    }}
    .highlight-cell {{
      color: #38bdf8;
      font-weight: 700;
    }}
    .pill {{
      display: inline-block;
      padding: 3px 9px;
      border-radius: 999px;
      font-size: 0.74rem;
      font-weight: 600;
      white-space: nowrap;
    }}
    .pill-green {{ color: #6ee7b7; background: rgba(16, 185, 129, 0.16); border: 1px solid rgba(16, 185, 129, 0.5); }}
    .pill-red {{ color: #fca5a5; background: rgba(239, 68, 68, 0.16); border: 1px solid rgba(239, 68, 68, 0.5); }}
    .pill-amber {{ color: #fcd34d; background: rgba(245, 158, 11, 0.16); border: 1px solid rgba(245, 158, 11, 0.5); }}
    .pill-muted {{ color: #cbd5e1; background: rgba(148, 163, 184, 0.14); border: 1px solid rgba(148, 163, 184, 0.4); }}
    .regime-dot {{
      display: inline-block;
      width: 9px;
      height: 9px;
      border-radius: 999px;
      margin-right: 7px;
    }}
    .ret-pos {{ color: #6ee7b7; }}
    .ret-neg {{ color: #fca5a5; }}
    .ret-flat {{ color: #e2e8f0; }}
    .calc-foot {{
      margin-top: 8px;
      font-size: 0.79rem;
      color: var(--muted);
      text-align: right;
    }}
    .chart-shell {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 6px;
      overflow: hidden;
    }}
    code {{
      background: #1e293b;
      color: #cbd5e1;
      padding: 1px 5px;
      border-radius: 4px;
      font-size: 0.79rem;
    }}
    footer {{
      margin-top: 20px;
      font-size: 0.79rem;
      color: var(--muted);
      line-height: 1.58;
      border-top: 1px solid var(--border);
      padding-top: 12px;
    }}
    @media (max-width: 640px) {{
      body {{ padding: 12px; }}
      h1 {{ font-size: 1.25rem; }}
      .card-value {{ font-size: 1.26rem; }}
      .calc-foot {{ text-align: left; }}
    }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>Global Liquidity &amp; Capital Allocation Cockpit</h1>
        <p class="subtitle">Howell Balance-Sheet Capacity (Shadow Monetary Base &times; Collateral Multiplier) + Weekly Guppy/ROC &middot; Point-in-Time Proof</p>
      </div>
      <div class="header-meta">
        <span class="badge">{html.escape(regime)} &middot; Wk {regime_weeks}</span>
        {alarm_badge}
        <span class="updated">H.4.1: {html.escape(latest_date)} &middot; BOJ: {html.escape(boj_last_date)}{market_meta} &middot; Updated {html.escape(updated_utc)}</span>
      </div>
    </header>

    {action_html}

    <section class="panel-section">
      <div class="section-head">
        <div>
          <h2>2. Howell Balance-Sheet Capacity Monitor (V4)</h2>
          <p class="section-sub">Shadow Monetary Base Velocity (40%) &middot; Collateral Mult &amp; Shadow Leverage (35%) &middot; Offshore USD &amp; Plumbing (25%) &middot; 2W confirmation</p>
        </div>
      </div>

      <div class="kpi-grid">
        <div class="card">
          <div class="card-label">Howell Capacity Composite</div>
          <div class="card-value">{html.escape(kpi_comp)}</div>
          <div class="card-sub">1W Delta: {html.escape(kpi_comp_1w)} pts &middot; 4W Delta: {html.escape(kpi_comp_4w)} pts<br>Confirmed Regime: Week {regime_weeks}</div>
        </div>
        <div class="card">
          <div class="card-label">Howell 3 Pillars (0–100)</div>
          <div class="card-value">{html.escape(kpi_smb_score)} <span class="unit-sm">SMB Vel</span></div>
          <div class="card-sub">SMB (40%): {html.escape(kpi_smb_score)} &middot; Collateral &amp; Lev (35%): {html.escape(kpi_cap_score)}<br>Plumbing (25%): {html.escape(kpi_plumb_score)} &middot; 3M Inflection: {html.escape(kpi_inf)}</div>
        </div>
        <div class="card">
          <div class="card-label">Shadow Monetary Base</div>
          <div class="card-value">{html.escape(kpi_smb)}</div>
          <div class="card-sub">G3 CBs: {html.escape(kpi_g3)} &middot; Custody: {html.escape(kpi_cust)} &middot; MMFs: {html.escape(kpi_mmf)}<br>6M ROC: {html.escape(kpi_smb_6m)} &middot; 3M ROC: {html.escape(kpi_smb_3m)}</div>
        </div>
        <div class="card">
          <div class="card-label">Collateral &amp; Repo Plumbing</div>
          <div class="card-value">{html.escape(kpi_move)} <span class="unit-sm">^MOVE</span></div>
          <div class="card-sub">CM 6M ROC: {html.escape(kpi_cm_6m)} &middot; Repo Vol*: {html.escape(kpi_sofr_vol)}<br><span{ccc_style}>CCC OAS*: {html.escape(kpi_ccc)}</span> &middot; SOFR&minus;EFFR*: {html.escape(kpi_sofr_effr)}</div>
        </div>
      </div>

      <div class="chart-shell">
        {chart_html}
      </div>
    </section>

    {backtest_html}

    <footer>
      <strong>Methodology &amp; Formulas (Howell Balance-Sheet Capacity V4):</strong>
      <code>Shadow Monetary Base (SMB) = G3 Central Banks + Foreign Custody (WMTSECL1/1000) + Shadow MMF Pool (WRMFNS)</code> (Billions USD), where
      <code>G3 = (WALCL/1000 &minus; WDTGAL/1000 &minus; RRPONTSYD) + (ECBASSETSW/1000 &times; DEXUSEU) + (JPNASSETS/10 &divide; DEXJPUS)</code>.
      <strong>Collateral Multiplier</strong> = <code>1 / (1 + ^MOVE/100)</code> (falls back to 20D trading-day realized <code>DGS10</code> vol if Yahoo <code>^MOVE</code> is unavailable).
      Composite weights (252W rolling percentiles):
      <strong>SMB Velocity (40%)</strong> = 55% 6M ROC + 45% 3M ROC;
      <strong>Collateral &amp; Leverage (35%)</strong> = 45% CM 6M ROC + 20% CM 3M ROC + 35% inverted <code>NFCILEVERAGE</code> 26W change;
      <strong>Offshore USD &amp; Plumbing (25%, inverted)</strong> = 35% <code>DTWEXBGS</code> 6M ROC + 25% <code>^MOVE</code> level + 20% <code>BAA10Y</code> + 20% <code>NFCI</code>.
      <strong>Hysteresis Confirmation:</strong> Regimes require 2 consecutive weeks to switch (deadbands: Expansion hold &ge;55, Contraction hold &lt;45, Stress hold &lt;25), except acute Stress (<code>plumbing &lt; 12</code>), which triggers immediately.
      Dashed trailing line marks the <code>{prov_count}</code> most recent week(s) past the latest monthly BOJ release (<code>{html.escape(boj_last_date)}</code>).
      *<strong>Tactical Watch / Credit Alarm:</strong> <code>SOFRVOL</code> displays daily Treasury repo volume; Credit Alarm fires when <code>BAMLH0A3HYC &ge; 10.0%</code> or <code>SOFR&minus;DFF &ge; +15 bps</code> without distorting the 10-year composite.
      <strong>Point-in-Time Execution (V3):</strong> Macro and technical signals observed on H.4.1 Wednesdays (released Thu 4:30pm ET) execute at Friday closes (Wed + 2 days), net of 10 bps one-way trading cost per unit of turnover.
      Each risky bucket is scaled continuously by <code>0.5 &times; GMMA Order + 0.5 &times; ROC(13W/26W) Score</code>, where <strong>Weekly GMMA</strong> is the 12-EMA ribbon (short 3/5/8/10/12/15W, long 30/35/40/45/50/60W) and <strong>ROC Score</strong> averages whether 13W and 26W returns are positive.
      <strong>3M Inflection Rescue</strong> upgrades Stress / Risk-Off to Neutral / Chop when blended 3M SMB/CM inflection reaches the &ge;70th percentile.
      <strong>Leader Rotation</strong> recycles 50% of broken-asset cash into the top-2 full-bull volatility-adjusted momentum leaders (capped at +15% per asset) only during Expansion/Neutral when Credit Alarm is inactive.
      Active portfolio rebalancing uses a 10% L1/2 drift tolerance. Historical backtest results are hypothetical research outputs — not personalized financial or tax advice.
    </footer>
  </div>
  {action_js}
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
            try:
                s = fetch_fred_series(session, series_id, api_key)
                print(f"  {series_id:<14} {len(s):>5} observations")
                raw_series[series_id] = s
            except RuntimeError as exc:
                if series_id in OPTIONAL_SERIES:
                    print(f"  {series_id:<14} WARNING: optional fetch failed ({exc})")
                    raw_series[series_id] = pd.Series(dtype="float64", name=series_id)
                else:
                    raise

    import allocation_engine as ae

    print("Fetching ^MOVE bond volatility index from Yahoo Finance...")
    move_series, move_note = ae.fetch_move_series()
    print(f"  ^MOVE          {move_note}")

    df = build_liquidity_dataset(raw_series, check_freshness=True, move_series=move_series)
    boj_last_date = raw_series["JPNASSETS"].index.max().strftime("%Y-%m-%d")
    export_csv(df, DATA_OUTPUT_PATH)

    allocation_bundle: Optional[Dict[str, Any]] = None
    try:
        print(f"Fetching {len(ae.ASSET_TICKERS)} market series from Yahoo Finance...")
        prices_df, data_source_note = ae.fetch_market_prices()
        print(f"  Market data    {data_source_note}")
        alloc_data = ae.compute_allocation_data(df, prices_df)
        backtest = ae.run_point_in_time_backtest(df, alloc_data)
        ticket = ae.build_weekly_action_ticket(df, alloc_data, data_source_note=data_source_note)
        ae.export_allocation_history(df, alloc_data, backtest, ae.ALLOCATION_HISTORY_PATH)
        allocation_bundle = {
            "ticket": ticket,
            "backtest": backtest,
            "data_source_note": f"{data_source_note} · {move_note}",
        }
    except Exception as exc:
        print(f"  WARNING: Allocation engine skipped ({exc})")

    export_html_dashboard(
        df,
        HTML_OUTPUT_PATH,
        boj_last_date=boj_last_date,
        allocation_bundle=allocation_bundle,
    )

    latest = df.iloc[-1]
    latest_date = df.index[-1].strftime("%Y-%m-%d")
    alarm_str = "ACTIVE" if bool(latest["credit_alarm"]) else "Normal"
    print(
        f"\nDone! H.4.1: {latest_date} | BOJ: {boj_last_date} | "
        f"Howell Composite: {latest['composite']:.1f}/100 ({latest['regime']}, Wk {int(latest['regime_weeks'])}) | "
        f"Credit Alarm: {alarm_str}\n"
        f"  Pillars : SMB Vel {latest['smb_score']:.1f} | Collateral & Lev {latest['capacity_score']:.1f} | "
        f"Plumbing {latest['plumbing_score']:.1f} | "
        f"SMB ${latest['shadow_monetary_base_bn'] / 1000.0:.2f}T | MOVE {latest['move_index']:.1f}"
    )
    if allocation_bundle is not None:
        t = allocation_bundle["ticket"]
        use_caution = bool(t["credit_alarm"])
        split_str = " | ".join(
            f"{a['ticker']} {(a['caution_weight'] if use_caution else a['target_weight']) * 100.0:.0f}%"
            for a in t["assets"]
        )
        print(f"  Action  : {t['action_status']}")
        print(f"  Split   : {split_str} ({'caution' if use_caution else 'standard'})")
        bt = allocation_bundle["backtest"]
        print(
            f"  Backtest: V3 Guppy+ROC {bt['dynamic']['cagr_pct']:.1f}% CAGR / {bt['dynamic']['max_dd_pct']:.1f}% MaxDD "
            f"(Calmar {bt['dynamic']['calmar']:.2f}) vs Static {bt['static']['cagr_pct']:.1f}% / "
            f"{bt['static']['max_dd_pct']:.1f}% (Calmar {bt['static']['calmar']:.2f})"
        )
        print(f"  AllocCSV: {ae.ALLOCATION_HISTORY_PATH}")
    print(f"  CSV     : {DATA_OUTPUT_PATH}")
    print(f"  HTML    : {HTML_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
