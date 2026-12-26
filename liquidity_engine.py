"""Howell-inspired global liquidity monitor and weekly allocation page.

An approximation built from free public data. It is NOT Michael Howell's (CrossBorder
Capital) model: it leaves out China's central bank and non-US private bank credit.

  - Broad Money & Bank Credit Velocity (45%):
      Broad Liquidity Pool = G3 Central Banks (US Net Liq + ECB USD + BoJ USD)
      + Foreign Official Treasury Custody (WMTSECL1) + Shadow Money Market Pool
      (WRMFNS) + Weekly US Commercial Bank Credit (TOTBKCR, Fed H.8).
      Scored on 55% 6M ROC + 45% 3M ROC percentiles.
  - Collateral Multiplier & Shadow Leverage Velocity (30%):
      Collateral Multiplier = 1 / (1 + MOVE / 100) from daily ICE BofA ^MOVE
      (switches cleanly across the FULL history to 20D trading-day DGS10 realized vol
      if ^MOVE coverage is insufficient or stale — never splices two scales).
      Scored on 45% CM 6M ROC + 20% CM 3M ROC + 35% NFCILEVERAGE 26W chg (inv).
  - Financial Conditions Momentum (25%):
      Uses 13-week DIRECTION (changes), not inverted static fear levels:
      35% Broad USD 6M ROC (inv) + 25% BAA10Y 13W chg (inv) + 25% NFCI 13W chg (inv)
      + 15% ^MOVE 13W chg (inv).

Anti-whipsaw regime confirmation:
  - Hysteresis deadbands (Expansion hold >=55, Contraction hold <45, Stress hold <25)
  - 2-week consecutive confirmation required to switch regimes, except acute Stress (<12).

Historical publication-lag hygiene:
  - Shifts JPNASSETS (+35d), TOTBKCR (+10d), and DTWEXBGS (+5d) forward to approximate
    release dates. WRMFNS follows the real H.6 calendar: monthly on the fourth Tuesday
    since Feb 2021 (+16d before that). Retrospective Chicago Fed NFCI/NFCILEVERAGE
    revisions are not modeled.

Tactical watch series (BAMLH0A3HYC, SOFR, DFF, SOFRVOL) drive the informational Credit
Watch display and repo-volume readout without distorting the 10-year composite score
or overriding the symmetric 10-year buy-only signal.

Renders one weekly instruction, the holdings calculator and the backtest into
`docs/index.html`. Orders are hidden when the page or any price is too old.

Writes:
  - data/liquidity_history.csv
  - data/move_history.csv (via allocation_engine)
  - data/market_prices.csv (via allocation_engine)
  - data/allocation_history.csv (via allocation_engine)
  - data/ticket_log.csv (one row per ticket shown, via allocation_engine)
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
MAX_LAGGED_WEEKLY_STALE_DAYS = 60  # H.6 is monthly: its newest week is normally 16-51 days old
MAX_MONTHLY_STALE_DAYS = 75  # Dated the 1st, released early the next month (up to ~66 days)
WALCL_WARN_STALE_DAYS = 9
MAX_WALCL_CLOCK_STALE_DAYS = 16
MOVE_MIN_COVERAGE_RATIO = 0.90

# Approximate real-world FRED release lags (calendar days) for lagged series
PUBLICATION_LAG_DAYS: Dict[str, int] = {
    "JPNASSETS": 35,  # Monthly BOJ balance sheet released ~next month
    "WRMFNS": 16,     # Only before Feb 2021; see h6_available_dates for the monthly calendar
    "TOTBKCR": 10,    # Weekly H.8 Wed level released Friday ~9d later
    "DTWEXBGS": 5,    # Weekly Monday release for prior week
}

H6_MONTHLY_START = pd.Timestamp("2021-02-01")  # H.6 went from weekly to monthly on 2021-02-23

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
#   TOTBKCR      : Billions of USD (Weekly, H.8 ~9d)    -> / 1.0    => Billions USD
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
    "TOTBKCR": ("bank_credit_bn", 1.0),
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
    "TOTBKCR",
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
    "bank_credit_bn",
    "broad_liquidity_bn",
    "broad_6m_roc_pct",
    "broad_3m_roc_pct",
    "smb_6m_roc_pct",
    "smb_3m_roc_pct",
    "move_index",
    "move_13w_chg",
    "collateral_mult",
    "cm_6m_roc_pct",
    "cm_3m_roc_pct",
    "nfci_leverage",
    "nfci_lev_26w_chg",
    "baa10y_pct",
    "baa_13w_chg",
    "nfci",
    "nfci_13w_chg",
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
    "bank_credit_bn": 2,
    "broad_liquidity_bn": 2,
    "broad_6m_roc_pct": 3,
    "broad_3m_roc_pct": 3,
    "smb_6m_roc_pct": 3,
    "smb_3m_roc_pct": 3,
    "move_index": 2,
    "move_13w_chg": 2,
    "collateral_mult": 4,
    "cm_6m_roc_pct": 3,
    "cm_3m_roc_pct": 3,
    "nfci_leverage": 4,
    "nfci_lev_26w_chg": 4,
    "baa10y_pct": 3,
    "baa_13w_chg": 3,
    "nfci": 4,
    "nfci_13w_chg": 4,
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
    as_of_date: Optional[pd.Timestamp] = None,
    max_walcl_clock_stale_days: int = MAX_WALCL_CLOCK_STALE_DAYS,
) -> None:
    """Fail loudly if any core FRED series is missing/stale vs WALCL or WALCL is stale vs clock."""
    walcl = raw_series.get("WALCL")
    if walcl is None or walcl.empty:
        raise RuntimeError("Core series 'WALCL' is missing or empty.")

    walcl_last = walcl.index.max()
    stale_errors = []

    if as_of_date is not None:
        as_of_ts = pd.Timestamp(as_of_date)
        if as_of_ts.tzinfo is not None:
            as_of_ts = as_of_ts.tz_convert("UTC").tz_localize(None)
        as_of_ts = as_of_ts.normalize()
        clock_age = (as_of_ts - walcl_last).days
        if clock_age > max_walcl_clock_stale_days:
            stale_errors.append(
                f"WALCL: last obs {walcl_last.date()} is {clock_age}d behind today ({as_of_ts.date()}), limit {max_walcl_clock_stale_days}d"
            )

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


def h6_available_dates(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Map each WRMFNS week (ending Monday) to the date it was actually published.

    Since Feb 2021 all weeks that start in a month are released together on the fourth
    Tuesday of the following month. Earlier weeks use the old ~16-day lag.
    """
    out = []
    for obs in index:
        if obs < H6_MONTHLY_START:
            out.append(obs + pd.Timedelta(days=PUBLICATION_LAG_DAYS["WRMFNS"]))
            continue
        month = (obs - pd.Timedelta(days=6)).replace(day=1) + pd.DateOffset(months=1)
        first_tuesday = month + pd.Timedelta(days=(1 - month.day_of_week) % 7)
        out.append(first_tuesday + pd.Timedelta(days=21))
    return pd.DatetimeIndex(out)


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
    apply_publication_lags: bool = True,
    as_of_date: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    """Align raw FRED series & ^MOVE to WALCL Wednesdays and compute Howell-inspired scores.

    When `apply_publication_lags` is True, shifts JPNASSETS (+35d), WRMFNS (H.6 calendar), and
    DTWEXBGS (+5d) forward before calendar-day alignment so historical backtests reflect
    approximate release availability. Uses unshifted JPNASSETS max date for `is_provisional`.
    Never splices ^MOVE and DGS10 realized vol inside the same rolling percentile window.
    """
    if check_freshness:
        validate_freshness(raw_series, as_of_date=as_of_date)
    elif "WALCL" not in raw_series or raw_series["WALCL"].empty:
        raise ValueError("WALCL series is required and cannot be empty.")

    converted: Dict[str, pd.Series] = {}
    for series_id, (col_name, divisor) in FRED_SERIES.items():
        s = raw_series.get(series_id, pd.Series(dtype="float64"))
        if s.empty:
            converted[col_name] = pd.Series(dtype="float64")
            continue
        s_conv = s / divisor
        if apply_publication_lags and series_id in PUBLICATION_LAG_DAYS:
            s_conv = s_conv.copy()
            if series_id == "WRMFNS":
                s_conv = s_conv.sort_index()
                s_conv.index = h6_available_dates(s_conv.index)
            else:
                s_conv.index = s_conv.index + pd.Timedelta(days=PUBLICATION_LAG_DAYS[series_id])
            s_conv = s_conv[~s_conv.index.duplicated(keep="last")].sort_index()
        converted[col_name] = s_conv

    walcl_dates = raw_series["WALCL"].index.sort_values()
    non_empty = [s for s in converted.values() if not s.empty]
    min_date = min(min(s.index.min() for s in non_empty), walcl_dates.min())
    max_date = max(max(s.index.max() for s in non_empty), walcl_dates.max())
    daily_index = pd.date_range(start=min_date, end=max_date, freq="D")

    monthly_cols = {FRED_SERIES[sid][0] for sid in CORE_MONTHLY_SERIES}
    lagged_weekly_cols = {FRED_SERIES[sid][0] for sid in CORE_LAGGED_WEEKLY_SERIES}
    lag_by_col = {
        FRED_SERIES[sid][0]: lag
        for sid, lag in PUBLICATION_LAG_DAYS.items()
        if sid in FRED_SERIES
    }
    daily_df = pd.DataFrame(index=daily_index)
    for col_name, s in converted.items():
        if s.empty:
            daily_df[col_name] = np.nan
            continue
        extra_lag = lag_by_col.get(col_name, 0) if apply_publication_lags else 0
        if col_name in monthly_cols:
            limit = MAX_MONTHLY_STALE_DAYS + extra_lag
        elif col_name in lagged_weekly_cols:
            limit = MAX_LAGGED_WEEKLY_STALE_DAYS + extra_lag
        else:
            limit = MAX_WEEKLY_STALE_DAYS + extra_lag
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

    # Non-splicing ^MOVE check: only use ^MOVE if it covers >=90% of WALCL dates AND
    # reaches within MAX_WEEKLY_STALE_DAYS of the latest WALCL date. Otherwise use
    # dgs10_vol_bps across the ENTIRE history so one rolling percentile never mixes scales.
    use_move = False
    move_col = pd.Series(np.nan, index=daily_index, dtype="float64")
    if move_series is not None and not move_series.empty:
        mv = move_series.dropna().sort_index()
        mv = mv[~mv.index.duplicated(keep="last")]
        if not mv.empty:
            mv_re = mv.reindex(daily_index).ffill(limit=MAX_WEEKLY_STALE_DAYS)
            mv_on_walcl = mv_re.reindex(walcl_dates)
            coverage = float(mv_on_walcl.notna().mean()) if len(walcl_dates) > 0 else 0.0
            tail_age_days = (walcl_dates.max() - mv.index.max()).days
            if coverage >= MOVE_MIN_COVERAGE_RATIO and tail_age_days <= MAX_WEEKLY_STALE_DAYS:
                use_move = True
                move_col = mv_re
    daily_df["move_index"] = move_col

    df = daily_df.reindex(walcl_dates).copy()
    df.index.name = "date"

    if use_move:
        # Interior holiday gaps only; head/tail never spliced with a different scale
        df["move_index"] = df["move_index"].ffill().bfill()
        move_source = "^MOVE"
    else:
        df["move_index"] = df["dgs10_vol_bps"]
        move_source = "DGS10 20D Vol (Full Fallback)"

    # Central Bank Balance Sheets, Shadow Monetary Base & Broad Liquidity Pool (Billions of USD)
    df["us_net_liq_bn"] = df["fed_assets_bn"] - df["tga_bn"] - df["rrp_bn"]
    df["ecb_usd_bn"] = df["ecb_assets_eur_bn"] * df["eur_usd"]
    df["boj_usd_bn"] = df["boj_assets_jpy_bn"] / df["jpy_per_usd"]
    df["g3_liquidity_bn"] = df["us_net_liq_bn"] + df["ecb_usd_bn"] + df["boj_usd_bn"]
    df["shadow_monetary_base_bn"] = (
        df["g3_liquidity_bn"] + df["foreign_custody_bn"] + df["mmf_shadow_bn"]
    )
    df["broad_liquidity_bn"] = df["shadow_monetary_base_bn"] + df["bank_credit_bn"]

    # Rates of change, collateral multiplier & 13W financial conditions direction
    df["g3_6m_roc_pct"] = df["g3_liquidity_bn"].pct_change(MOMENTUM_WEEKS) * 100.0
    df["g3_3m_roc_pct"] = df["g3_liquidity_bn"].pct_change(INFLECTION_WEEKS) * 100.0
    df["smb_6m_roc_pct"] = df["shadow_monetary_base_bn"].pct_change(MOMENTUM_WEEKS) * 100.0
    df["smb_3m_roc_pct"] = df["shadow_monetary_base_bn"].pct_change(INFLECTION_WEEKS) * 100.0
    df["broad_6m_roc_pct"] = df["broad_liquidity_bn"].pct_change(MOMENTUM_WEEKS) * 100.0
    df["broad_3m_roc_pct"] = df["broad_liquidity_bn"].pct_change(INFLECTION_WEEKS) * 100.0
    df["usd_6m_roc_pct"] = df["broad_usd"].pct_change(MOMENTUM_WEEKS) * 100.0
    df["collateral_mult"] = 1.0 / (1.0 + df["move_index"] / 100.0)
    df["cm_6m_roc_pct"] = df["collateral_mult"].pct_change(MOMENTUM_WEEKS) * 100.0
    df["cm_3m_roc_pct"] = df["collateral_mult"].pct_change(INFLECTION_WEEKS) * 100.0
    df["nfci_lev_26w_chg"] = df["nfci_leverage"] - df["nfci_leverage"].shift(MOMENTUM_WEEKS)
    df["baa_13w_chg"] = df["baa10y_pct"] - df["baa10y_pct"].shift(INFLECTION_WEEKS)
    df["nfci_13w_chg"] = df["nfci"] - df["nfci"].shift(INFLECTION_WEEKS)
    df["move_13w_chg"] = df["move_index"] - df["move_index"].shift(INFLECTION_WEEKS)
    df["sofr_effr_bps"] = (df["sofr_pct"] - df["effr_pct"]) * 100.0

    # Legacy Quantity (retained in CSV for reference only)
    df["qty_score"] = rolling_percentile_rank(
        df["g3_liquidity_bn"], window=ROLLING_PCT_WEEKS, min_periods=MIN_PCT_PERIODS, invert=False
    )

    # Pillar 1 (45%): Broad Money & Bank Credit Velocity (SMB + Weekly US H.8 Bank Credit)
    s_broad6 = rolling_percentile_rank(
        df["broad_6m_roc_pct"], window=ROLLING_PCT_WEEKS, min_periods=MIN_PCT_PERIODS, invert=False
    )
    s_broad3 = rolling_percentile_rank(
        df["broad_3m_roc_pct"], window=ROLLING_PCT_WEEKS, min_periods=MIN_PCT_PERIODS, invert=False
    )
    df["smb_score"] = 0.55 * s_broad6 + 0.45 * s_broad3

    # Pillar 2 (30%): Collateral Multiplier & Shadow Leverage Velocity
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

    # Pillar 3 (25%): Financial Conditions Momentum (direction, NOT inverted static fear levels)
    s_usd_roc = rolling_percentile_rank(
        df["usd_6m_roc_pct"], window=ROLLING_PCT_WEEKS, min_periods=MIN_PCT_PERIODS, invert=True
    )
    s_baa_chg = rolling_percentile_rank(
        df["baa_13w_chg"], window=ROLLING_PCT_WEEKS, min_periods=MIN_PCT_PERIODS, invert=True
    )
    s_nfci_chg = rolling_percentile_rank(
        df["nfci_13w_chg"], window=ROLLING_PCT_WEEKS, min_periods=MIN_PCT_PERIODS, invert=True
    )
    s_move_chg = rolling_percentile_rank(
        df["move_13w_chg"], window=ROLLING_PCT_WEEKS, min_periods=MIN_PCT_PERIODS, invert=True
    )
    df["plumbing_score"] = (
        0.35 * s_usd_roc + 0.25 * s_baa_chg + 0.25 * s_nfci_chg + 0.15 * s_move_chg
    )

    # Backwards-compatible aliases consumed by allocation_engine & regime classifier
    df["impulse_score"] = df["smb_score"]
    df["inflection_score"] = 0.60 * s_broad3 + 0.40 * s_cm3
    df["stress_score"] = df["plumbing_score"]

    # Broad Global Liquidity Composite (0-100)
    df["composite"] = (
        0.45 * df["smb_score"]
        + 0.30 * df["capacity_score"]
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
        out_empty = valid[CSV_COLUMNS].copy()
        out_empty.attrs["move_source"] = move_source
        return out_empty

    valid["raw_regime"] = valid.apply(classify_regime, axis=1)
    confirmed = classify_confirmed_regimes(valid)
    valid["regime"] = confirmed["regime"]
    valid["regime_weeks"] = confirmed["regime_weeks"].astype(int)
    valid["regime_changed"] = confirmed["regime_changed"].astype(bool)

    out_df = valid[CSV_COLUMNS].copy()
    out_df.attrs["move_source"] = move_source
    return out_df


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
            f"Broad Liquidity Score (0–100) — Latest: {latest_comp:.1f}",
            "Three parts: Broad Money & Bank Credit (45%) · Collateral & Leverage (30%) · Conditions Mom (25%)",
            "Broad Liquidity Pool, Bank Credit & Shadow Monetary Base ($ Trillions)",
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
            name="Liquidity score",
            line=dict(color="#38bdf8", width=2.4),
            hovertemplate="%{x|%Y-%m-%d}<br>Liquidity score: %{y:.1f} / 100<extra></extra>",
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
                hovertemplate="%{x|%Y-%m-%d}<br>Liquidity score (Japan data lags): %{y:.1f} / 100<extra></extra>",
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
            y=df["smb_score"] if "smb_score" in df.columns else df["impulse_score"],
            mode="lines",
            name="Broad Money & Bank Credit (45%)",
            line=dict(color="#f59e0b", width=1.9),
            hovertemplate="%{x|%Y-%m-%d}<br>Money & Bank Credit: %{y:.1f}<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["capacity_score"] if "capacity_score" in df.columns else df["inflection_score"],
            mode="lines",
            name="Collateral & Leverage (30%)",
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
            name="Conditions Momentum (25%)",
            line=dict(color="#10b981", width=1.9),
            hovertemplate="%{x|%Y-%m-%d}<br>Conditions Mom: %{y:.1f}<extra></extra>",
        ),
        row=2,
        col=1,
    )

    # Panel 3: Broad Liquidity Pool, Bank Credit & Shadow Monetary Base ($T)
    if "broad_liquidity_bn" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["broad_liquidity_bn"] / 1000.0,
                mode="lines",
                name="Broad Liquidity Pool ($T)",
                line=dict(color="#38bdf8", width=2.4),
                hovertemplate="%{x|%Y-%m-%d}<br>Broad Liquidity: $%{y:.3f}T<extra></extra>",
            ),
            row=3,
            col=1,
        )
    if "bank_credit_bn" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["bank_credit_bn"] / 1000.0,
                mode="lines",
                name="US Bank Credit / H.8 ($T)",
                line=dict(color="#fb7185", width=1.9),
                hovertemplate="%{x|%Y-%m-%d}<br>US Bank Credit: $%{y:.3f}T<extra></extra>",
            ),
            row=3,
            col=1,
        )
    if "shadow_monetary_base_bn" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["shadow_monetary_base_bn"] / 1000.0,
                mode="lines",
                name="Shadow Monetary Base ($T)",
                line=dict(color="#22d3ee", width=2.0),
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


def _render_action_and_calculator_section(
    allocation_bundle: Dict[str, Any], built_at: Optional[datetime] = None
) -> tuple[str, str]:
    """Build Section 1: one instruction box, holdings entry, and the reasons underneath.

    The server-rendered page never contains an order. Orders appear only once the browser has
    checked the page's age, the price ages and that holdings were confirmed today.
    """
    import allocation_engine as ae

    ticket = allocation_bundle["ticket"]
    built = built_at or datetime.now(timezone.utc)
    colors = {
        "alert": ("#fca5a5", "rgba(239, 68, 68, 0.14)", "#ef4444"),
        "deploy": ("#6ee7b7", "rgba(16, 185, 129, 0.14)", "#10b981"),
    }
    banner_fg, banner_bg, banner_border = colors.get(
        ticket["action_level"], ("#bae6fd", "rgba(56, 189, 248, 0.12)", "#38bdf8")
    )
    credit_alarm = bool(ticket["credit_alarm"])
    checked_attr = " checked" if credit_alarm else ""
    rebal_tol_pct = int(ticket["rebal_tol_pct"])

    price_cls = "pill-red" if ticket["block_reasons"] else "pill-green"
    pills = [
        f'<span class="pill {price_cls}">Oldest price: {html.escape(ticket["oldest_price_date"])}</span>',
        f'<span class="pill pill-muted">Trends: Wednesday close {html.escape(ticket["trend_as_of_date"])}</span>',
        f'<span class="pill {"pill-amber" if ticket["macro_is_stale"] else "pill-muted"}">'
        f'Liquidity data: {html.escape(ticket["macro_as_of_date"])}</span>',
    ]
    if ticket["is_provisional"]:
        pills.append('<span class="pill pill-muted">Japan data is monthly and lags</span>')

    alarm_note = ""
    if ticket["credit_alarm_reasons"]:
        reasons = "; ".join(html.escape(r) for r in ticket["credit_alarm_reasons"])
        alarm_note = f'<div class="alarm-note">Credit Alarm is on (experimental): {reasons}.</div>'

    holding_inputs = []
    rows_html = []
    js_assets = []
    pill_for = {"Rising": "pill-green", "Watch": "pill-amber", "Falling": "pill-red"}
    for asset in ticket["assets"]:
        ticker = asset["ticker"]
        safe_id = ticker.lower().replace("-", "_")
        active_w = asset["caution_weight"] if credit_alarm else asset["target_weight"]
        tlabel = asset["trend_label"]
        avg_html = ""
        if ticker != "SHY":
            avg_html = (
                f'<div class="cell-sub">Price vs 40-week average: '
                f'{html.escape(_fmt_num(asset.get("pct_vs_sma40"), "+.1f", suffix="%"))}</div>'
            )
        holding_inputs.append(
            f"""<label class="field"><span>{html.escape(asset['label'])} <code>{html.escape(ticker)}</code></span>
              <input class="holding-input" id="holding-{safe_id}" type="number" min="0" step="any" value="0" inputmode="decimal" /></label>"""
        )
        rows_html.append(
            f"""<tr>
              <td><strong>{html.escape(asset['label'])}</strong> <code>{html.escape(ticker)}</code><div class="cell-sub">{html.escape(asset['role'])}</div></td>
              <td class="num">{html.escape(_fmt_num(asset["price"], ",.2f", prefix="$"))}<div class="cell-sub">{html.escape(asset['price_date'])}</div></td>
              <td><span class="pill {pill_for.get(tlabel, 'pill-muted')}">{html.escape(tlabel)}</span>{avg_html}</td>
              <td class="num" id="alloc-pct-{safe_id}">{active_w * 100.0:.1f}%</td>
              <td class="num" id="own-pct-{safe_id}">&ndash;</td>
              <td class="num" id="target-usd-{safe_id}">&ndash;</td>
              <td class="num" id="trade-order-{safe_id}">&ndash;</td>
              <td class="note-cell">{html.escape(asset['action_note'])}</td>
            </tr>"""
        )
        js_assets.append(
            {
                "id": safe_id,
                "ticker": ticker,
                "target": round(float(asset["target_weight"]), 6),
                "caution": round(float(asset["caution_weight"]), 6),
            }
        )

    config = {
        "assets": js_assets,
        "driftLimit": rebal_tol_pct / 100.0,
        "limitMult": ae.ASSET_LIMIT_MULT,
        "limitAdd": ae.ASSET_LIMIT_ADD,
        "builtAt": built.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "maxPageAgeDays": ae.MAX_PAGE_AGE_DAYS,
        "blockReasons": ticket["block_reasons"],
    }

    section_html = f"""
    <section class="panel-section">
      <div class="today-box today-wait" id="today-box" role="status" aria-live="polite">
        <div class="today-title" id="today-title">Today: enter your holdings to get your instruction</div>
        <div class="today-body" id="today-body">Orders need JavaScript. If nothing changes when you type below, do not trade from this page.</div>
      </div>

      <div class="steps">
        <h2>1. What you own now, in dollars</h2>
        <div class="field-grid">
          {''.join(holding_inputs)}
          <label class="field"><span>New cash to invest today</span>
            <input class="holding-input" id="deposit-input" type="number" min="0" step="any" value="0" inputmode="decimal" /></label>
        </div>
        <h2>2. Confirm</h2>
        <label class="confirm-label"><input id="confirm-toggle" type="checkbox" /> I updated these numbers today</label>
        <div class="cell-sub" id="holdings-date"></div>
        <h2>3. Place the orders in the box above, then press this</h2>
        <button type="button" id="done-btn" class="btn-main" disabled>I placed these trades</button>
        <button type="button" id="clear-holdings-btn" class="btn-ghost">Clear numbers</button>
        <div class="cell-sub">Your numbers are saved only in this browser.</div>
      </div>

      <details class="why">
        <summary>Why, and the full table</summary>
        <div class="freshness-bar">{''.join(pills)}</div>
        <div class="action-banner" style="color:{banner_fg};background:{banner_bg};border-color:{banner_border};">
          <div class="action-headline">{html.escape(ticket['action_headline'])}</div>
          <div class="action-body">{html.escape(ticket['action_summary'])}</div>
          {alarm_note}
        </div>
        <label class="toggle-label">
          <input id="caution-toggle" type="checkbox"{checked_attr} />
          Use Credit Alarm caution (experimental: rarely triggered before 2025, so barely tested)
        </label>
        <div class="table-wrap">
          <table class="data-table">
            <thead><tr>
              <th>Asset</th><th class="num">Price</th><th>Trend</th><th class="num">Target</th>
              <th class="num">You own</th><th class="num">Target $</th><th class="num">Order</th><th>Note</th>
            </tr></thead>
            <tbody>{''.join(rows_html)}</tbody>
          </table>
        </div>
      </details>
    </section>
    """

    config_json = json.dumps(config).replace("</", "<\\/")
    script_html = "<script>\n" + _CALCULATOR_JS.replace("__CONFIG__", config_json) + "\n</script>"
    return section_html, script_html


_CALCULATOR_JS = r"""
(function() {
  const CFG = __CONFIG__;
  const ASSETS = CFG.assets;
  const KEY = "gl_cockpit_v3_state", OLD_KEY = "gl_cockpit_v2_state";
  const $ = function(id) { return document.getElementById(id); };
  const cash = $("deposit-input"), caution = $("caution-toggle"), confirmBox = $("confirm-toggle"), doneBtn = $("done-btn");
  let confirmedOn = "", current = null;

  function today() {
    const d = new Date();
    return d.getFullYear() + "-" + String(d.getMonth() + 1).padStart(2, "0") + "-" + String(d.getDate()).padStart(2, "0");
  }
  function usd(v) { return "$" + Math.round(Math.abs(v)).toLocaleString("en-US"); }
  function sum(a) { return a.reduce(function(x, y) { return x + y; }, 0); }
  function read(el) {
    const t = String(el.value).trim();
    if (t === "") return (el.validity && el.validity.badInput) ? NaN : 0;
    const v = Number(t);
    return Number.isFinite(v) && v >= 0 ? v : NaN;
  }

  // Same rule as needs_rebalance() in allocation_engine.py, checked after new cash is added.
  function decide(h, newCash, w) {
    const total = sum(h) + newCash;
    const target = w.map(function(x) { return total * x; });
    const none = w.map(function() { return 0; });
    if (total <= 0) return { mode: "empty", trades: none, target: target, drift: 0, over: [] };
    if (sum(h) <= 0) return { mode: "buy", trades: w.map(function(x) { return newCash * x; }), target: target, drift: 0, over: [] };
    const need = target.map(function(t, i) { return Math.max(0, t - h[i]); });
    const needSum = sum(need);
    const buys = need.map(function(n, i) { return needSum > 0 ? newCash * n / needSum : newCash * w[i]; });
    const after = h.map(function(x, i) { return (x + buys[i]) / total; });
    const drift = 0.5 * sum(after.map(function(x, i) { return Math.abs(x - w[i]); }));
    const over = [];
    after.forEach(function(x, i) {
      if (x > CFG.limitMult * w[i] && x > w[i] + CFG.limitAdd) over.push(i);
    });
    if (drift >= CFG.driftLimit || over.length) {
      return { mode: "rebalance", trades: target.map(function(t, i) { return t - h[i]; }), target: target, drift: drift, over: over };
    }
    return { mode: newCash > 0 ? "buy" : "nothing", trades: buys, target: target, drift: drift, over: over };
  }

  function blockers() {
    const out = CFG.blockReasons.slice();
    const age = (Date.now() - Date.parse(CFG.builtAt)) / 86400000;
    if (!(age <= CFG.maxPageAgeDays)) out.unshift("this page is " + Math.floor(age) + " days old");
    return out;
  }
  function box(cls, title, body) {
    $("today-box").className = "today-box " + cls;
    $("today-title").textContent = title;
    $("today-body").textContent = body;
  }
  function list(trades, sign) {
    return ASSETS.map(function(a, i) { return { t: a.ticker, v: trades[i] * sign }; })
      .filter(function(x) { return x.v >= 0.5; })
      .sort(function(x, y) { return y.v - x.v; })
      .map(function(x) { return x.t + " " + usd(x.v); }).join(", ");
  }
  function save() {
    const h = {};
    ASSETS.forEach(function(a) { h[a.id] = $("holding-" + a.id).value; });
    try { localStorage.setItem(KEY, JSON.stringify({ holdings: h, confirmedOn: confirmedOn })); } catch (_e) {}
  }
  function load() {
    try {
      const st = JSON.parse(localStorage.getItem(KEY) || localStorage.getItem(OLD_KEY) || "{}");
      ASSETS.forEach(function(a) {
        const v = parseFloat((st.holdings || {})[a.id]);
        if (Number.isFinite(v) && v >= 0) $("holding-" + a.id).value = String(v);
      });
      confirmedOn = typeof st.confirmedOn === "string" ? st.confirmedOn : "";
    } catch (_e) {}
  }

  function update() {
    const w = ASSETS.map(function(a) { return caution.checked ? a.caution : a.target; });
    const h = ASSETS.map(function(a) { return read($("holding-" + a.id)); });
    const c = read(cash);
    const valid = h.concat([c]).every(Number.isFinite);
    const confirmed = confirmedOn === today();
    const stop = blockers();
    confirmBox.checked = confirmed;
    $("holdings-date").textContent = confirmedOn ? "Numbers last confirmed: " + confirmedOn : "Numbers not confirmed yet";

    const d = valid ? decide(h, c, w) : null;
    current = null;
    if (stop.length) {
      box("today-stop", "Do not trade from this page", "Reason: " + stop.join("; ") + ". Run the monitor again to refresh it.");
    } else if (!valid) {
      box("today-stop", "Fix a number first", "Every box needs a dollar amount of zero or more.");
    } else if (d.mode === "empty") {
      box("today-wait", "Today: enter your holdings to get your instruction", "Type what each asset is worth now, plus any new cash, then tick the box.");
    } else if (!confirmed) {
      box("today-wait", "Today: check your numbers, then tick the box", "Orders stay hidden until you confirm that your holdings are up to date today.");
    } else {
      const sells = list(d.trades, -1), buys = list(d.trades, 1);
      if (!sells && !buys) {
        box("today-ok", "Today: do nothing", "You are within your limits. Check again after next Thursday's update.");
      } else {
        current = { h: h, trades: d.trades };
        const parts = [];
        if (sells) parts.push("SELL " + sells);
        if (buys) parts.push("BUY " + buys);
        let why = "Invest your new cash. Sell nothing.";
        if (d.over.length) {
          why = "You own far too much " + d.over.map(function(i) { return ASSETS[i].ticker; }).join(" and ") + " compared with target, so rebalance everything. Sell first, then buy.";
        } else if (d.mode === "rebalance") {
          why = "Your portfolio is " + (d.drift * 100).toFixed(1) + "% off target (limit " + (CFG.driftLimit * 100).toFixed(0) + "%). Sell first, then buy.";
        }
        box(sells ? "today-act" : "today-ok", "Today: " + parts.join(". Then "), why);
      }
    }
    doneBtn.disabled = !current;

    const showOrders = !stop.length && valid && confirmed && d.mode !== "empty";
    ASSETS.forEach(function(a, i) {
      const tot = valid ? sum(h) : 0;
      const tr = showOrders ? d.trades[i] : 0;
      $("alloc-pct-" + a.id).textContent = (w[i] * 100).toFixed(1) + "%";
      $("own-pct-" + a.id).textContent = tot > 0 ? (h[i] / tot * 100).toFixed(1) + "%" : "\u2013";
      $("target-usd-" + a.id).textContent = showOrders ? usd(d.target[i]) : "\u2013";
      const el = $("trade-order-" + a.id);
      el.textContent = !showOrders ? "\u2013" : tr >= 0.5 ? "Buy " + usd(tr) : tr <= -0.5 ? "Sell " + usd(tr) : "None";
      el.className = "num " + (tr >= 0.5 ? "trade-buy" : tr <= -0.5 ? "trade-sell" : "trade-hold");
    });
  }

  load();
  ASSETS.forEach(function(a) {
    $("holding-" + a.id).addEventListener("input", function() { save(); update(); });
  });
  cash.addEventListener("input", update);
  caution.addEventListener("change", update);
  confirmBox.addEventListener("change", function() { confirmedOn = confirmBox.checked ? today() : ""; save(); update(); });
  // Record the new balances and clear the cash, so the same orders can never be shown twice.
  doneBtn.addEventListener("click", function() {
    update();
    if (!current) return;
    ASSETS.forEach(function(a, i) { $("holding-" + a.id).value = (current.h[i] + current.trades[i]).toFixed(2); });
    cash.value = "0";
    save(); update();
  });
  $("clear-holdings-btn").addEventListener("click", function() {
    ASSETS.forEach(function(a) { $("holding-" + a.id).value = "0"; });
    cash.value = "0"; confirmedOn = "";
    save(); update();
  });
  document.addEventListener("visibilitychange", update);
  setInterval(update, 60000);
  document.querySelectorAll("details").forEach(function(d) {
    d.addEventListener("toggle", function() { window.dispatchEvent(new Event("resize")); });
  });
  update();
})();
"""


def _render_backtest_section(allocation_bundle: Dict[str, Any]) -> str:
    """Build Section 3 HTML: 10-Year Approximate Point-in-Time Backtest, Ablation & Stress Checks."""
    import allocation_engine as ae

    bt = allocation_bundle["backtest"]
    dyn = bt["dynamic"]
    sta = bt["static"]
    dca_a = bt["dca_active"]
    dca_sr = bt.get("dca_static_rebal", bt["dca_static"])
    exb_v2, exb_st = bt["stress_checks"]["ex_btc"]["v2"], bt["stress_checks"]["ex_btc"]["static"]
    tax_lo, tax_hi = (bt["after_tax"][r] for r in ae.TAX_RATES)
    lo_pct, hi_pct = (f"{r * 100:.0f}%" for r in ae.TAX_RATES)

    bt_fig = ae.build_backtest_figure(bt)
    bt_chart_html = bt_fig.to_html(
        full_html=False,
        include_plotlyjs=False,
        config={"displaylogo": False, "responsive": True},
    )

    comp_rows = []
    for row in bt.get("model_comparison", []):
        is_winner = bool(row.get("is_winner", False))
        row_cls = ' class="winner-row"' if is_winner else ""
        badge_html = ' <span class="pill pill-muted">Best Sharpe in this test</span>' if is_winner else ""
        comp_rows.append(
            f"""<tr{row_cls}>
              <td><strong>{html.escape(row['name'])}</strong>{badge_html}</td>
              <td class="num">{row['cagr_pct']:.1f}%</td>
              <td class="num">{row['max_dd_pct']:.1f}%</td>
              <td class="num"><strong>{row['calmar']:.2f}</strong></td>
              <td class="num">{row['sharpe']:.2f}</td>
              <td class="num">{row['sortino']:.2f}</td>
              <td class="num">{row['ulcer_index']:.2f}</td>
              <td class="num">{row['annual_turnover_pct']:.1f}%</td>
              <td class="num">{row['rebal_events']}</td>
            </tr>"""
        )

    stress_rows_html = []
    sc = bt.get("stress_checks", {})
    rec5 = sc.get("recent_5y")
    if rec5:
        for key in ("v2", "legacy_v3", "pure_sma40", "static"):
            r = rec5[key]
            stress_rows_html.append(
                f"""<tr>
                  <td>Since 2022 ({html.escape(rec5['label'])})</td>
                  <td><strong>{html.escape(r['name'])}</strong></td>
                  <td class="num">{r['cagr_pct']:.1f}%</td>
                  <td class="num">{r['max_dd_pct']:.1f}%</td>
                  <td class="num">{r['sharpe']:.2f}</td>
                  <td class="num">{r['calmar']:.2f}</td>
                </tr>"""
            )
    hf = sc.get("high_friction_50bps")
    if hf:
        for key in ("v2", "legacy_v3", "static"):
            r = hf[key]
            stress_rows_html.append(
                f"""<tr>
                  <td>High Friction ({hf['cost_bps']:.0f} bps one-way)</td>
                  <td><strong>{html.escape(r['name'])}</strong></td>
                  <td class="num">{r['cagr_pct']:.1f}%</td>
                  <td class="num">{r['max_dd_pct']:.1f}%</td>
                  <td class="num">{r['sharpe']:.2f}</td>
                  <td class="num">{r['calmar']:.2f}</td>
                </tr>"""
            )
    exb = sc.get("ex_btc")
    if exb:
        for key in ("v2", "static"):
            r = exb[key]
            stress_rows_html.append(
                f"""<tr>
                  <td>Ex-BTC Attribution (BTC &rarr; SHY)</td>
                  <td><strong>{html.escape(r['name'])}</strong></td>
                  <td class="num">{r['cagr_pct']:.1f}%</td>
                  <td class="num">{r['max_dd_pct']:.1f}%</td>
                  <td class="num">{r['sharpe']:.2f}</td>
                  <td class="num">{r['calmar']:.2f}</td>
                </tr>"""
            )

    stress_table_html = ""
    if stress_rows_html:
        stress_table_html = f"""
      <h3 class="sub-heading">Harder tests</h3>
      <div class="table-wrap" style="margin-bottom:18px;">
        <table class="data-table">
          <thead>
            <tr>
              <th>Stress Test</th>
              <th>Strategy</th>
              <th class="num">CAGR</th>
              <th class="num">Max DD</th>
              <th class="num">Sharpe (ex-SHY)</th>
              <th class="num">Calmar</th>
            </tr>
          </thead>
          <tbody>
            {''.join(stress_rows_html)}
          </tbody>
        </table>
      </div>"""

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
          <h2>Backtest, not proof</h2>
          <p class="section-sub">{html.escape(bt['start_date'])} to {html.escape(bt['end_date'])}. These rules were chosen on the same history that scores them, after trying several versions. Expect less in real use.</p>
        </div>
      </div>

      <div class="kpi-grid">
        <div class="card">
          <div class="card-label">This system, before tax</div>
          <div class="card-value">{dyn['cagr_pct']:.1f}% <span class="unit-sm">a year</span></div>
          <div class="card-sub">Worst drop: <strong>{dyn['max_dd_pct']:.1f}%</strong><br>Fixed mix: {sta['cagr_pct']:.1f}% a year, worst drop {sta['max_dd_pct']:.1f}%</div>
        </div>
        <div class="card">
          <div class="card-label">Without Bitcoin</div>
          <div class="card-value">{exb_v2['cagr_pct']:.1f}% <span class="unit-sm">a year</span></div>
          <div class="card-sub">Worst drop: <strong>{exb_v2['max_dd_pct']:.1f}%</strong><br>Fixed mix: {exb_st['cagr_pct']:.1f}% a year, worst drop {exb_st['max_dd_pct']:.1f}%</div>
        </div>
        <div class="card">
          <div class="card-label">After {lo_pct} tax (estimate)</div>
          <div class="card-value">{tax_lo['v2']['cagr_pct']:.1f}% <span class="unit-sm">a year</span></div>
          <div class="card-sub">Fixed mix: {tax_lo['static']['cagr_pct']:.1f}% a year<br>At {hi_pct} tax: {tax_hi['v2']['cagr_pct']:.1f}% vs {tax_hi['static']['cagr_pct']:.1f}%</div>
        </div>
        <div class="card">
          <div class="card-label">Investing $1,000 a week, before tax</div>
          <div class="card-value">${dca_a['ending_value']:,.0f}</div>
          <div class="card-sub">From ${dca_a['total_contributed']:,.0f} paid in. Worst drop: {dca_a['max_dd_pct']:.1f}%<br>Fixed mix: ${dca_sr['ending_value']:,.0f}, worst drop {dca_sr['max_dd_pct']:.1f}%</div>
        </div>
      </div>

      <div class="chart-shell" style="margin-bottom:18px;">
        {bt_chart_html}
      </div>

      <h3 class="sub-heading">Compared with simpler rules</h3>
      <div class="table-wrap" style="margin-bottom:18px;">
        <table class="data-table">
          <thead>
            <tr>
              <th>Strategy</th>
              <th class="num">CAGR</th>
              <th class="num">Max DD</th>
              <th class="num">Calmar</th>
              <th class="num">Sharpe (ex-SHY)</th>
              <th class="num">Sortino</th>
              <th class="num">Ulcer</th>
              <th class="num">Turnover/Yr</th>
              <th class="num">Rebalances</th>
            </tr>
          </thead>
          <tbody>
            {''.join(comp_rows)}
          </tbody>
        </table>
      </div>
      {stress_table_html}
      <h3 class="sub-heading">Average return over the next 13 weeks, by regime (p10 = bad case)</h3>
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


def _render_visual_signal_section(
    df: pd.DataFrame,
    allocation_bundle: Dict[str, Any],
) -> tuple[str, str]:
    """Render the clean visual BUY RISK vs DON'T BUY hero section and Buy-Only DCA drawer block."""
    import allocation_engine as ae

    bs = allocation_bundle["binary_signal"]
    prices_df = allocation_bundle["prices_df"]
    is_buy = bool(bs["is_buy_now"])
    hero_cls = "hero-buy" if is_buy else "hero-pause"
    dot_label = "GREEN LIGHT" if is_buy else "RED LIGHT"
    streak_w = int(bs["streak_weeks"])
    streak_str = f"Week {streak_w} (since {bs['streak_start_date']})"
    smooth_now = bs.get("smooth_score_now")
    comp_str = f"{smooth_now:.1f} / 100" if smooth_now is not None else "N/A"

    freshness_pills = [
        f'<span class="pill pill-muted">Macro H.4.1: {html.escape(bs["macro_as_of_date"])}</span>',
        f'<span class="pill pill-green">Markets: {html.escape(bs["market_as_of_date"])}</span>',
    ]
    if bs.get("macro_is_stale"):
        freshness_pills.append(
            f'<span class="pill pill-amber">Macro {int(bs["macro_lag_days"])}d behind market</span>'
        )
    if bs.get("is_provisional"):
        pw = int(bs.get("provisional_weeks", 0))
        freshness_pills.append(
            f'<span class="pill pill-amber">BOJ Provisional: {pw} wk{"s" if pw != 1 else ""} lagged</span>'
        )

    vis_fig = ae.build_visual_signal_figure(df, prices_df, bs)
    vis_chart_html = vis_fig.to_html(
        full_html=False,
        include_plotlyjs="cdn",
        div_id="visual-signal-chart",
        config={"displaylogo": False, "responsive": True},
    )

    stats = bs["stats"]
    f13 = stats["fwd_13w"]

    def _fmt_pct(v: Optional[float]) -> str:
        return "N/A" if v is None else f"{v:+.1f}%"

    checklist_items = []
    for item in bs["flip_conditions"]:
        mark_cls = "chk-ok" if item["met"] else "chk-no"
        mark_sym = "&#10003;" if item["met"] else "&#10007;"
        checklist_items.append(
            f"""<li>
              <span class="chk-icon {mark_cls}">{mark_sym}</span>
              <div>
                <strong>{html.escape(item['label'])}</strong>
                <div class="cell-sub">{html.escape(item['detail'])}</div>
              </div>
            </li>"""
        )

    flip_heading = (
        "What keeps the light Green?"
        if is_buy
        else "What flips the light to Green?"
    )

    pillars_line = ""
    if bs.get("pillars"):
        parts = [f"{html.escape(p['short_label'])} <strong>{p['score']:.0f}</strong>" for p in bs["pillars"]]
        pillars_line = f'<div class="pillar-line">{" &middot; ".join(parts)}</div>'

    whipsaws = int(stats.get("whipsaw_count", 0))
    hero_html = f"""
    <section class="visual-hero-wrap">
      <div class="freshness-bar">
        {''.join(freshness_pills)}
      </div>

      <div class="hero-signal {hero_cls}">
        <div class="hero-top">
          <span class="hero-tag">{dot_label}</span>
          <span class="hero-meta">{html.escape(streak_str)} &middot; 6W Broad Liquidity Trend: <strong>{html.escape(comp_str)}</strong></span>
        </div>
        <div class="hero-title">{html.escape(bs['signal_title'])}</div>
        <div class="hero-action">{html.escape(bs['signal_action'])}</div>
        <div class="hero-reason">{html.escape(bs['plain_reason'])}</div>
      </div>

      <div class="chart-toolbar">
        <div class="asset-tabs" role="tablist" aria-label="Select risk asset">
          <button type="button" class="asset-tab active" data-asset="SPY">Stocks (SPY)</button>
          <button type="button" class="asset-tab" data-asset="BTC">Crypto (BTC)</button>
        </div>
      </div>
      <div class="chart-shell hero-chart">
        {vis_chart_html}
      </div>

      <div class="summary-grid">
        <div class="card card-green-tint">
          <div class="card-label">Green (Buy Risk) &middot; Avg 3M Return</div>
          <div class="card-value">SPY {html.escape(_fmt_pct(f13['spy_green']))}</div>
          <div class="card-sub">BTC: <strong>{html.escape(_fmt_pct(f13['btc_green']))}</strong> &middot; {stats['pct_green']:.0f}% of weeks<br>Invest new cash + deploy parked T-Bills</div>
        </div>
        <div class="card card-red-tint">
          <div class="card-label">Red (Don't Buy) &middot; Avg 3M Return</div>
          <div class="card-value">SPY {html.escape(_fmt_pct(f13['spy_red']))}</div>
          <div class="card-sub">BTC: <strong>{html.escape(_fmt_pct(f13['btc_red']))}</strong> &middot; {stats['pct_red']:.0f}% of weeks<br>{stats['flip_count']} flips &middot; {whipsaws} whipsaws (&le;3w)</div>
        </div>
        <div class="card">
          <div class="card-label">{html.escape(flip_heading)}</div>
          <ul class="checklist">
            {''.join(checklist_items)}
          </ul>
          {pillars_line}
        </div>
      </div>
    </section>
    """

    dca = stats["buy_only_dca"]
    r5 = dca.get("recent_5y", {})

    def _dca_row(label: str, sig: Dict[str, Any], bld: Dict[str, Any]) -> str:
        return f"""
            <tr>
              <td><strong>{html.escape(label)}</strong></td>
              <td class="num">${sig['ending_value']:,.0f} <span class="cell-sub">({sig['total_return_pct']:+.1f}%)</span></td>
              <td class="num">${bld['ending_value']:,.0f} <span class="cell-sub">({bld['total_return_pct']:+.1f}%)</span></td>
              <td class="num">{sig['max_dd_pct']:.1f}%</td>
              <td class="num">{bld['max_dd_pct']:.1f}%</td>
            </tr>"""

    dca_rows_html = (
        _dca_row("Stocks (SPY) — Full History", dca["spy_signal"], dca["spy_blind"])
        + _dca_row("Crypto (BTC) — Full History", dca["btc_signal"], dca["btc_blind"])
    )
    if r5:
        dca_rows_html += (
            _dca_row("Stocks (SPY) — Recent 5Y", r5["spy_signal"], r5["spy_blind"])
            + _dca_row("Crypto (BTC) — Recent 5Y", r5["btc_signal"], r5["btc_blind"])
        )

    r5_note = (
        f" · Recent 5Y: {html.escape(r5['start_date'])} to {html.escape(r5['end_date'])} ({r5['weeks']} wks)"
        if r5
        else ""
    )
    dca_drawer_html = f"""
    <section class="panel-section">
      <div class="section-head">
        <div>
          <h2>Buy-Only DCA Check (Never Sell)</h2>
          <p class="section-sub">{html.escape(dca['start_date'])} to {html.escape(dca['end_date'])} ({dca['weeks']} wks){r5_note} &middot; $1,000/wk: on Red weeks park cash in T-Bills (SHY); on Green weeks deploy parked cash + $1,000 into the Risk Asset. Existing holdings are never sold.</p>
        </div>
      </div>
      <div class="table-wrap">
        <table class="data-table">
          <thead>
            <tr>
              <th>Asset &amp; Window ($1k/wk)</th>
              <th class="num">With Signal Ending Value</th>
              <th class="num">Blind DCA Ending Value</th>
              <th class="num">Signal Max DD</th>
              <th class="num">Blind Max DD</th>
            </tr>
          </thead>
          <tbody>
            {dca_rows_html}
          </tbody>
        </table>
      </div>
      <p class="section-sub" style="margin-top:8px;">Honest note: the biggest buy-only boost is on high-beta Crypto (BTC), where stepping aside during Broad Liquidity contractions avoids dumping fresh cash into crypto winters. On Stocks (SPY), pausing during squeezes trims drawdowns and slightly edges or matches blind weekly buying — so keeping a small auto-buy running on SPY is also fine if you prefer.</p>
    </section>
    """
    return hero_html, dca_drawer_html


def export_html_dashboard(
    df: pd.DataFrame,
    output_path: Path = HTML_OUTPUT_PATH,
    boj_last_date: str = "N/A",
    allocation_bundle: Optional[Dict[str, Any]] = None,
    built_at: Optional[datetime] = None,
) -> None:
    """Render the clean visual BUY RISK vs DON'T BUY dashboard with collapsed Under-the-Hood drawer."""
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
    built_at = built_at or datetime.now(timezone.utc)
    updated_utc = built_at.strftime("%Y-%m-%d %H:%M UTC")
    prov_count = int(df["is_provisional"].sum())

    visual_html = ""
    dca_drawer_html = ""
    backtest_html = ""
    market_meta = ""
    has_visual = (
        allocation_bundle is not None
        and "binary_signal" in allocation_bundle
        and "prices_df" in allocation_bundle
    )
    if has_visual:
        visual_html, dca_drawer_html = _render_visual_signal_section(df, allocation_bundle)
        backtest_html = _render_backtest_section(allocation_bundle)
        note = allocation_bundle.get("data_source_note", "")
        if note:
            market_meta = f" &middot; Market: {html.escape(note)}"
    elif allocation_bundle is not None:
        backtest_html = _render_backtest_section(allocation_bundle)
        note = allocation_bundle.get("data_source_note", "")
        if note:
            market_meta = f" &middot; Market: {html.escape(note)}"

    fig = build_dashboard_figure(df)
    chart_html = fig.to_html(
        full_html=False,
        include_plotlyjs=False if has_visual else "cdn",
        config={"displaylogo": False, "responsive": True},
    )

    kpi_comp = _fmt_num(latest["composite"], ".1f", suffix=" / 100")
    kpi_comp_1w = _fmt_num(prev_1w_comp, "+.1f")
    kpi_comp_4w = _fmt_num(prev_4w_comp, "+.1f")

    kpi_smb_score = _fmt_num(latest.get("smb_score", latest.get("impulse_score")), ".1f")
    kpi_cap_score = _fmt_num(latest.get("capacity_score", latest.get("inflection_score")), ".1f")
    kpi_plumb_score = _fmt_num(latest.get("plumbing_score", latest.get("stress_score")), ".1f")
    kpi_inf = _fmt_num(latest.get("inflection_score"), ".1f")

    kpi_broad = _fmt_num(latest.get("broad_liquidity_bn", latest.get("shadow_monetary_base_bn")), ".2f", prefix="$", suffix="T", scale=1000.0)
    kpi_bank = _fmt_num(latest.get("bank_credit_bn"), ".2f", prefix="$", suffix="T", scale=1000.0)
    kpi_smb = _fmt_num(latest.get("shadow_monetary_base_bn"), ".2f", prefix="$", suffix="T", scale=1000.0)
    kpi_g3 = _fmt_num(latest["g3_liquidity_bn"], ".2f", prefix="$", suffix="T", scale=1000.0)
    kpi_broad_6m = _fmt_num(latest.get("broad_6m_roc_pct", latest.get("smb_6m_roc_pct")), "+.2f", suffix="%")
    kpi_broad_3m = _fmt_num(latest.get("broad_3m_roc_pct", latest.get("smb_3m_roc_pct")), "+.2f", suffix="%")

    kpi_move = _fmt_num(latest.get("move_index"), ".1f")
    move_source_label = str(df.attrs.get("move_source", "^MOVE"))
    kpi_cm_6m = _fmt_num(latest.get("cm_6m_roc_pct"), "+.1f", suffix="%")
    kpi_sofr_vol = _fmt_num(latest.get("sofr_vol_bn"), ".2f", prefix="$", suffix="T/d", scale=1000.0)
    kpi_ccc = _fmt_num(latest["ccc_oas_pct"], ".2f", suffix="%")
    kpi_sofr_effr = _fmt_num(latest["sofr_effr_bps"], "+.1f", suffix=" bps")

    ccc_style = ' style="color:#fca5a5;font-weight:700;"' if (pd.notna(latest["ccc_oas_pct"]) and float(latest["ccc_oas_pct"]) >= CREDIT_ALARM_CCC_OAS_PCT) else ""
    alarm_badge = (
        '<span class="badge badge-alarm">Credit Watch On (info)</span>'
        if credit_alarm
        else '<span class="badge badge-ok">Credit Watch Normal</span>'
    )

    page_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Global Liquidity Signal</title>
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
      max-width: 1280px;
      margin: 0 auto;
    }}
    header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      margin-bottom: 16px;
      padding-bottom: 12px;
      border-bottom: 1px solid var(--border);
    }}
    h1 {{
      margin: 0;
      font-size: 1.45rem;
      font-weight: 700;
      letter-spacing: -0.02em;
    }}
    h2 {{
      margin: 0;
      font-size: 1.1rem;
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
      padding: 4px 11px;
      border-radius: 999px;
      font-size: 0.78rem;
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
      font-size: 0.76rem;
      color: var(--muted);
    }}
    .freshness-bar {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 12px;
    }}
    .visual-hero-wrap {{
      margin-bottom: 22px;
    }}
    .hero-signal {{
      border: 2px solid;
      border-radius: 16px;
      padding: 22px 24px;
      margin-bottom: 16px;
    }}
    .hero-buy {{
      background: linear-gradient(135deg, rgba(16, 185, 129, 0.20), rgba(15, 23, 42, 0.95));
      border-color: #10b981;
    }}
    .hero-pause {{
      background: linear-gradient(135deg, rgba(239, 68, 68, 0.22), rgba(15, 23, 42, 0.95));
      border-color: #ef4444;
    }}
    .hero-top {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      margin-bottom: 8px;
    }}
    .hero-tag {{
      font-size: 0.76rem;
      font-weight: 800;
      letter-spacing: 0.10em;
      padding: 4px 10px;
      border-radius: 999px;
    }}
    .hero-buy .hero-tag {{
      color: #022c22;
      background: #34d399;
    }}
    .hero-pause .hero-tag {{
      color: #450a0a;
      background: #f87171;
    }}
    .hero-meta {{
      font-size: 0.85rem;
      color: #cbd5e1;
    }}
    .hero-title {{
      font-size: clamp(1.65rem, 3.6vw, 2.35rem);
      font-weight: 800;
      letter-spacing: -0.02em;
      line-height: 1.15;
    }}
    .hero-buy .hero-title {{ color: #6ee7b7; }}
    .hero-pause .hero-title {{ color: #fca5a5; }}
    .hero-action {{
      margin-top: 8px;
      font-size: 1.06rem;
      font-weight: 600;
      color: #f8fafc;
    }}
    .hero-reason {{
      margin-top: 6px;
      font-size: 0.92rem;
      color: #cbd5e1;
      line-height: 1.48;
      max-width: 920px;
    }}
    .hero-chart {{
      margin-bottom: 16px;
    }}
    .chart-toolbar {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 8px;
    }}
    .asset-tabs {{
      display: inline-flex;
      gap: 6px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 4px;
    }}
    .asset-tab {{
      appearance: none;
      border: 0;
      border-radius: 7px;
      padding: 7px 14px;
      font-size: 0.86rem;
      font-weight: 700;
      cursor: pointer;
      color: #cbd5e1;
      background: transparent;
      transition: background 0.15s ease, color 0.15s ease;
    }}
    .asset-tab:hover {{
      color: #f8fafc;
      background: rgba(148, 163, 184, 0.14);
    }}
    .asset-tab.active {{
      color: #020617;
      background: #38bdf8;
    }}
    .summary-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
      gap: 12px;
    }}
    .card-green-tint {{
      border-color: rgba(16, 185, 129, 0.35);
      background: rgba(16, 185, 129, 0.06);
    }}
    .card-red-tint {{
      border-color: rgba(239, 68, 68, 0.35);
      background: rgba(239, 68, 68, 0.06);
    }}
    .checklist {{
      list-style: none;
      margin: 8px 0 0;
      padding: 0;
      display: flex;
      flex-direction: column;
      gap: 9px;
    }}
    .checklist li {{
      display: flex;
      align-items: flex-start;
      gap: 9px;
      font-size: 0.84rem;
      line-height: 1.38;
    }}
    .chk-icon {{
      display: inline-flex;
      align-items: center;
      justify-content: center;
      width: 20px;
      height: 20px;
      border-radius: 999px;
      font-size: 0.74rem;
      font-weight: 800;
      flex-shrink: 0;
      margin-top: 1px;
    }}
    .chk-ok {{ color: #6ee7b7; background: rgba(16, 185, 129, 0.22); border: 1px solid #10b981; }}
    .chk-no {{ color: #fca5a5; background: rgba(239, 68, 68, 0.22); border: 1px solid #ef4444; }}
    .pillar-line {{
      margin-top: 10px;
      padding-top: 9px;
      border-top: 1px solid var(--border);
      font-size: 0.78rem;
      color: var(--muted);
    }}
    .pillar-line strong {{ color: #e2e8f0; }}
    .under-hood {{
      margin-top: 22px;
      border: 1px solid var(--border);
      border-radius: 14px;
      background: rgba(15, 23, 42, 0.55);
      padding: 0 18px;
    }}
    .under-hood[open] {{
      padding-bottom: 18px;
    }}
    .under-hood > summary {{
      cursor: pointer;
      list-style: none;
      padding: 15px 4px;
      font-size: 0.96rem;
      font-weight: 700;
      color: #cbd5e1;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }}
    .under-hood > summary::-webkit-details-marker {{ display: none; }}
    .under-hood > summary::after {{
      content: "Click to expand";
      font-size: 0.78rem;
      font-weight: 500;
      color: var(--muted);
    }}
    .under-hood[open] > summary::after {{
      content: "Click to collapse";
    }}
    .under-hood-body {{
      padding-top: 12px;
      border-top: 1px solid var(--border);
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
      .hero-signal {{ padding: 16px; }}
      .card-value {{ font-size: 1.26rem; }}
    }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>Global Liquidity Signal</h1>
        <p class="subtitle">Buy-only indicator: Green = put new cash into Risk Assets &middot; Red = park new cash in Cash / T-Bills (never sell)</p>
      </div>
      <div class="header-meta">
        <span class="badge">{html.escape(regime)} &middot; Wk {regime_weeks}</span>
        {alarm_badge}
        <span class="updated">Updated {html.escape(updated_utc)}</span>
      </div>
    </header>

    {visual_html}

    <details class="under-hood">
      <summary>Under the Hood: Liquidity Plumbing, Buy-Only DCA Check &amp; Methodology</summary>
      <div class="under-hood-body">
        {dca_drawer_html}

        <section class="panel-section">
          <div class="section-head">
            <div>
              <h2>Broad Global Liquidity monitor (Howell-inspired)</h2>
              <p class="section-sub">Broad Money &amp; Bank Credit Velocity (45%) &middot; Collateral &amp; Leverage (30%) &middot; Financial Conditions Momentum (25%) &middot; 2W confirmation{market_meta}</p>
            </div>
          </div>

          <div class="kpi-grid">
            <div class="card">
              <div class="card-label">Broad Liquidity Score</div>
              <div class="card-value">{html.escape(kpi_comp)}</div>
              <div class="card-sub">1W Delta: {html.escape(kpi_comp_1w)} pts &middot; 4W Delta: {html.escape(kpi_comp_4w)} pts<br>Confirmed Regime: Week {regime_weeks}</div>
            </div>
            <div class="card">
              <div class="card-label">Three parts (0–100)</div>
              <div class="card-value">{html.escape(kpi_smb_score)} <span class="unit-sm">Money &amp; Credit</span></div>
              <div class="card-sub">Money &amp; Credit (45%): {html.escape(kpi_smb_score)} &middot; Collateral &amp; Lev (30%): {html.escape(kpi_cap_score)}<br>Conditions Mom (25%): {html.escape(kpi_plumb_score)} &middot; 3M Inflection: {html.escape(kpi_inf)}</div>
            </div>
            <div class="card">
              <div class="card-label">Broad Liquidity Pool</div>
              <div class="card-value">{html.escape(kpi_broad)}</div>
              <div class="card-sub">SMB: {html.escape(kpi_smb)} (G3: {html.escape(kpi_g3)}) &middot; US Bank Credit: {html.escape(kpi_bank)}<br>6M ROC: {html.escape(kpi_broad_6m)} &middot; 3M ROC: {html.escape(kpi_broad_3m)}</div>
            </div>
            <div class="card">
              <div class="card-label">Collateral &amp; Credit Watch*</div>
              <div class="card-value">{html.escape(kpi_move)} <span class="unit-sm">{html.escape(move_source_label)}</span></div>
              <div class="card-sub">CM 6M ROC: {html.escape(kpi_cm_6m)} &middot; Repo Vol*: {html.escape(kpi_sofr_vol)}<br><span{ccc_style}>CCC OAS*: {html.escape(kpi_ccc)}</span> &middot; SOFR&minus;EFFR*: {html.escape(kpi_sofr_effr)}</div>
            </div>
          </div>

          <div class="chart-shell">
            {chart_html}
          </div>
        </section>

        {backtest_html}

        <footer>
          <strong>Not personal financial or tax advice.</strong> Hypothetical research outputs.
          <p><strong>Binary Buy-Only Signal (100% Symmetric 10Y Rule):</strong> Uses a <strong>6-week EMA</strong> of the Broad Liquidity Score to remove weekly whipsaws. <strong>BUY RISK (Green)</strong> turns on when the 6W trend reaches <strong>&ge; 48</strong>. <strong>DON'T BUY RISK (Red)</strong> turns on when the 6W trend falls <strong>&lt; 42</strong>. *Credit Watch (<code>BAMLH0A3HYC</code> &amp; <code>SOFR&minus;DFF</code>) is <strong>informational only</strong> and does <em>not</em> override the Green/Red signal, because FRED serves only ~3 years of <code>BAMLH0A3HYC</code> history (which would distort backtests vs 2020/2022). Dashed line marks the {prov_count} week(s) past the latest BOJ release ({html.escape(boj_last_date)}).</p>
          <p><strong>Broad Liquidity score (Howell-inspired):</strong> Free public data proxy (excludes China PBoC &amp; non-US private bank credit). <code>Broad Liquidity = Fed Net Liq + ECB USD + BOJ USD + WMTSECL1 + WRMFNS + TOTBKCR (Fed H.8 weekly US bank credit)</code>. 252W percentiles: Broad Money &amp; Bank Credit Velocity 45%, Collateral Mult &amp; Leverage 30%, Financial Conditions Momentum 25% (13W <em>changes</em> in BAA10Y, NFCI, ^MOVE + 6M USD ROC, inverted so easing scores high instead of penalizing scary bottoms). Historical release lags applied: <code>JPNASSETS</code> +35d, <code>TOTBKCR</code> +10d, <code>DTWEXBGS</code> +5d, <code>WRMFNS</code> H.6 calendar; retrospective Chicago Fed NFCI revisions are not modeled. If <code>^MOVE</code> is missing or stale, the whole history switches to 20D realized <code>DGS10</code> vol (never spliced).</p>
        </footer>
      </div>
    </details>
  </div>
  <script>
    (function() {{
      const tabs = document.querySelectorAll(".asset-tab");
      const chartEl = document.getElementById("visual-signal-chart");
      if (chartEl && tabs.length) {{
        tabs.forEach(function(btn) {{
          btn.addEventListener("click", function() {{
            if (!window.Plotly || !chartEl.data) return;
            const isSpy = btn.getAttribute("data-asset") === "SPY";
            tabs.forEach(function(b) {{ b.classList.toggle("active", b === btn); }});
            const vis = chartEl.data.map(function(_t, i) {{
              return i < 3 ? isSpy : (i < 6 ? !isSpy : true);
            }});
            window.Plotly.restyle(chartEl, {{ visible: vis }});
            window.Plotly.relayout(chartEl, {{
              "yaxis.type": isSpy ? "linear" : "log",
              "yaxis.title.text": isSpy ? "SPY ($)" : "BTC ($ log)"
            }});
          }});
        }});
      }}
      const drawer = document.querySelector("details.under-hood");
      if (drawer) {{
        drawer.addEventListener("toggle", function() {{
          if (drawer.open && window.Plotly) {{
            drawer.querySelectorAll(".js-plotly-plot").forEach(function(el) {{
              window.Plotly.Plots.resize(el);
            }});
          }}
        }});
      }}
    }})();
  </script>
</body>
</html>
"""
    output_path.write_text(page_html, encoding="utf-8")


def main() -> None:
    api_key = get_api_key()
    as_of_date = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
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
    move_series, move_note = ae.fetch_move_series(as_of_date=as_of_date)
    print(f"  ^MOVE          {move_note}")

    df = build_liquidity_dataset(
        raw_series,
        check_freshness=True,
        move_series=move_series,
        apply_publication_lags=True,
        as_of_date=as_of_date,
    )
    boj_last_date = raw_series["JPNASSETS"].index.max().strftime("%Y-%m-%d")
    export_csv(df, DATA_OUTPUT_PATH)

    # Fail loudly (non-zero exit) if market prices or allocation engine fail so CI never
    # deploys a gutted dashboard missing Sections 1 & 3.
    print(f"Fetching {len(ae.ASSET_TICKERS)} market series from Yahoo Finance...")
    prices_df, data_source_note = ae.fetch_market_prices(as_of_date=as_of_date)
    print(f"  Market data    {data_source_note}")
    alloc_data = ae.compute_allocation_data(df, prices_df)
    backtest = ae.run_point_in_time_backtest(df, alloc_data)
    built_at = datetime.now(timezone.utc)
    ticket = ae.build_weekly_action_ticket(
        df, alloc_data, data_source_note=data_source_note, as_of_date=as_of_date
    )
    binary_signal = ae.compute_binary_signal(df, prices_df)
    ae.export_allocation_history(df, alloc_data, backtest, ae.ALLOCATION_HISTORY_PATH)
    allocation_bundle: Dict[str, Any] = {
        "ticket": ticket,
        "backtest": backtest,
        "binary_signal": binary_signal,
        "prices_df": prices_df,
        "data_source_note": f"{data_source_note} · {move_note}",
    }

    export_html_dashboard(
        df,
        HTML_OUTPUT_PATH,
        boj_last_date=boj_last_date,
        allocation_bundle=allocation_bundle,
        built_at=built_at,
    )
    ae.append_ticket_log(ticket, built_at.strftime("%Y-%m-%d %H:%M"))

    latest = df.iloc[-1]
    latest_date = df.index[-1].strftime("%Y-%m-%d")
    alarm_str = "ACTIVE" if bool(latest["credit_alarm"]) else "Normal"
    print(
        f"\nDone! H.4.1: {latest_date} | BOJ: {boj_last_date} | "
        f"Broad Liq score: {latest['composite']:.1f}/100 ({latest['regime']}, Wk {int(latest['regime_weeks'])}) | "
        f"Credit Watch: {alarm_str}\n"
        f"  Pillars : Money&Credit {latest['smb_score']:.1f} | Collateral&Lev {latest['capacity_score']:.1f} | "
        f"ConditionsMom {latest['plumbing_score']:.1f} | "
        f"BroadLiq ${latest['broad_liquidity_bn'] / 1000.0:.2f}T (BankCr ${latest['bank_credit_bn'] / 1000.0:.2f}T) | "
        f"{df.attrs.get('move_source', '^MOVE')} {latest['move_index']:.1f}"
    )
    t = allocation_bundle["ticket"]
    use_caution = bool(t["credit_alarm"])
    split_str = " | ".join(
        f"{a['ticker']} {(a['caution_weight'] if use_caution else a['target_weight']) * 100.0:.1f}%"
        for a in t["assets"]
    )
    print(f"  Market  : {t['market_as_of_date']} | Macro lag: {t['macro_lag_days']}d | Provisional: {t['is_provisional']}")
    print(f"  Signal  : {binary_signal['signal_title']} (Week {binary_signal['streak_weeks']}, since {binary_signal['streak_start_date']})")
    print(f"  Status  : {t['action_status']}")
    for reason in t["block_reasons"]:
        print(f"  BLOCKED : {reason}")
    print(f"  Split   : {split_str} ({'caution' if use_caution else 'standard'})")
    bt = allocation_bundle["backtest"]
    print(
        f"  Backtest: This system {bt['dynamic']['cagr_pct']:.1f}% CAGR / {bt['dynamic']['max_dd_pct']:.1f}% MaxDD "
        f"(Sharpe {bt['dynamic']['sharpe']:.2f}, Turn {bt['dynamic']['annual_turnover_pct']:.1f}%) vs "
        f"Fixed mix {bt['static']['cagr_pct']:.1f}% / {bt['static']['max_dd_pct']:.1f}% "
        f"(Sharpe {bt['static']['sharpe']:.2f})"
    )
    print(f"  AllocCSV: {ae.ALLOCATION_HISTORY_PATH}")
    print(f"  Tickets : {ae.TICKET_LOG_PATH}")
    print(f"  CSV     : {DATA_OUTPUT_PATH}")
    print(f"  HTML    : {HTML_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
