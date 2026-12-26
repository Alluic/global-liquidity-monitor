"""Allocation engine: weekly target weights, action ticket and backtest.

Combines the Howell-inspired liquidity regime from `liquidity_engine.py` with:
  - 40-week average trend check: an asset's target is halved into SHY after two
    consecutive WEDNESDAY closes at or below the average (live and backtest alike)
  - Experimental Credit Alarm: trims up to 10 points from SPY + BTC-USD into SHY
    (half to GLD when gold is not falling)
  - One rebalance rule: rebalance fully when the whole portfolio is 15% or more off
    target, OR any single asset is above twice its target and 5+ points over it

Assets: SPY (stocks), BTC-USD (Bitcoin), GLD (gold), DBC (commodities), SHY (1-3 year
US Treasuries; not T-bills, so it can lose a little).

Backtest timing: Wednesday signal, Friday close execution, 10 bps one-way cost.
Later revisions to Chicago Fed NFCI data are not modeled. The rules were chosen on the
same history that scores them, so treat results as a backtest, not proof.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
from plotly.subplots import make_subplots

ASSET_CONFIG: Dict[str, Dict[str, str]] = {
    "SPY": {"label": "Stocks", "role": "US shares"},
    "BTC-USD": {"label": "Bitcoin", "role": "Highest risk"},
    "GLD": {"label": "Gold", "role": "Hedge"},
    "DBC": {"label": "Commodities", "role": "Inflation hedge"},
    "SHY": {"label": "Short Treasuries", "role": "1-3 year, low risk"},
}

ASSET_TICKERS: List[str] = list(ASSET_CONFIG.keys())
RISKY_TICKERS: List[str] = ["SPY", "BTC-USD", "GLD", "DBC"]
CORE_RISK_TICKERS: List[str] = ["SPY", "BTC-USD"]
CASH_TICKER = "SHY"

BASE_STRATEGIC_WEIGHTS: Dict[str, float] = {
    "SPY": 0.45,
    "BTC-USD": 0.15,
    "GLD": 0.15,
    "DBC": 0.10,
    "SHY": 0.15,
}

REGIME_BASE_WEIGHTS: Dict[str, Dict[str, float]] = {
    "Expansion (Risk-On)": {
        "SPY": 0.50,
        "BTC-USD": 0.25,
        "GLD": 0.10,
        "DBC": 0.10,
        "SHY": 0.05,
    },
    "Neutral / Chop": {
        "SPY": 0.45,
        "BTC-USD": 0.15,
        "GLD": 0.15,
        "DBC": 0.10,
        "SHY": 0.15,
    },
    "Contraction (Headwind)": {
        "SPY": 0.25,
        "BTC-USD": 0.05,
        "GLD": 0.25,
        "DBC": 0.15,
        "SHY": 0.30,
    },
    "Stress / Risk-Off": {
        "SPY": 0.15,
        "BTC-USD": 0.00,
        "GLD": 0.25,
        "DBC": 0.05,
        "SHY": 0.55,
    },
}

REGIME_ORDER: List[str] = [
    "Expansion (Risk-On)",
    "Neutral / Chop",
    "Contraction (Headwind)",
    "Stress / Risk-Off",
]

MARKET_PRICES_PATH = Path("data") / "market_prices.csv"
MOVE_HISTORY_PATH = Path("data") / "move_history.csv"
MOVE_TICKER = "^MOVE"
ALLOCATION_HISTORY_PATH = Path("data") / "allocation_history.csv"
TICKET_LOG_PATH = Path("data") / "ticket_log.csv"

YAHOO_CHART_HOSTS: Tuple[str, ...] = (
    "https://query1.finance.yahoo.com/v8/finance/chart",
    "https://query2.finance.yahoo.com/v8/finance/chart",
)
MARKET_START_DATE = "2015-01-01"
REQUEST_TIMEOUT_SEC = 20
MAX_RETRIES_PER_HOST = 2
MAX_MARKET_CACHE_STALE_DAYS = 10
WALCL_WARN_STALE_DAYS = 9
MAX_PRICE_AGE_DAYS = 4   # Orders are blocked if any asset price is older than this at build time
MAX_PAGE_AGE_DAYS = 7    # Orders are blocked in the browser once the page is older than this

# Legacy V3 Weekly Guppy Multiple Moving Average (GMMA) & ROC parameters (ablation only)
GMMA_SHORT_SPANS: Tuple[int, ...] = (3, 5, 8, 10, 12, 15)
GMMA_LONG_SPANS: Tuple[int, ...] = (30, 35, 40, 45, 50, 60)
GMMA_ALL_SPANS: Tuple[int, ...] = GMMA_SHORT_SPANS + GMMA_LONG_SPANS
ROC_SHORT_WEEKS = 13
ROC_LONG_WEEKS = 26
VOL_LOOKBACK_WEEKS = 26
LEADER_MULT_THRESHOLD = 0.85
LEADER_REDEPLOY_FRAC = 0.50
LEADER_CAP_ADD = 0.15
LEADER_TOP_N = 2

TREND_SMA_WEEKS = 40
EXECUTION_LAG_DAYS = 2  # Wednesday H.4.1 -> Thursday release -> Friday close trade
ACTIVE_REBAL_TOL = 0.15
STATIC_REBAL_TOL = 0.15
DYNAMIC_REBAL_TOL = ACTIVE_REBAL_TOL
V2_SMA40_REBAL_TOL = ACTIVE_REBAL_TOL
V3_LEGACY_REBAL_TOL = 0.10
# Single-asset limit: above ASSET_LIMIT_MULT x target AND ASSET_LIMIT_ADD over target
ASSET_LIMIT_MULT = 2.0
ASSET_LIMIT_ADD = 0.05
TAX_RATES: Tuple[float, ...] = (0.24, 0.35)
TRADING_COST_BPS = 10.0  # One-way friction per unit of turnover (round-trip = 2x drift)
HIGH_FRICTION_BPS = 50.0
WEEKLY_DCA_AMOUNT = 1000.0
CAUTION_TRIM_MAX = 0.10


def _normalize_as_of_date(as_of_date: Optional[pd.Timestamp]) -> Optional[pd.Timestamp]:
    if as_of_date is None:
        return None
    ts = pd.Timestamp(as_of_date)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts.normalize()


def _fetch_single_yahoo_ticker(
    session: requests.Session,
    ticker: str,
    period1: int,
    period2: int,
) -> pd.Series:
    """Fetch daily adjusted closes for one ticker from Yahoo v8 JSON chart API."""
    params = {
        "period1": period1,
        "period2": period2,
        "interval": "1d",
    }
    headers = {"User-Agent": "Mozilla/5.0"}
    last_err = "unknown error"

    for host in YAHOO_CHART_HOSTS:
        url = f"{host}/{ticker}"
        for attempt in range(1, MAX_RETRIES_PER_HOST + 1):
            try:
                resp = session.get(
                    url,
                    params=params,
                    headers=headers,
                    timeout=REQUEST_TIMEOUT_SEC,
                )
                if resp.status_code in (429, 500, 502, 503, 504):
                    last_err = f"HTTP {resp.status_code} ({host})"
                    if attempt < MAX_RETRIES_PER_HOST:
                        time.sleep(1.5 * attempt)
                        continue
                    break
                if not resp.ok:
                    last_err = f"HTTP {resp.status_code} ({host})"
                    break

                payload = resp.json()
                results = payload.get("chart", {}).get("result")
                if not results:
                    last_err = f"Empty chart result ({host})"
                    break

                res0 = results[0]
                timestamps = res0.get("timestamp") or []
                indicators = res0.get("indicators") or {}
                adj_list = indicators.get("adjclose") or []
                quote_list = indicators.get("quote") or []
                values = None
                if adj_list and adj_list[0].get("adjclose"):
                    values = adj_list[0]["adjclose"]
                elif quote_list and quote_list[0].get("close"):
                    values = quote_list[0]["close"]

                if not timestamps or not values:
                    last_err = f"Missing price arrays ({host})"
                    break

                idx = (
                    pd.to_datetime(timestamps, unit="s", utc=True)
                    .tz_localize(None)
                    .normalize()
                )
                s = pd.Series(values, index=idx, dtype="float64", name=ticker).dropna()
                s = s[~s.index.duplicated(keep="last")].sort_index()
                if s.empty:
                    last_err = f"No valid prices ({host})"
                    break
                return s
            except (requests.RequestException, ValueError, KeyError, IndexError) as exc:
                last_err = f"{type(exc).__name__} ({host})"
                if attempt < MAX_RETRIES_PER_HOST:
                    time.sleep(1.0 * attempt)
                    continue

    raise RuntimeError(f"Failed to fetch Yahoo Finance data for '{ticker}': {last_err}")


def _load_cached_prices(cache_path: Path) -> Optional[pd.DataFrame]:
    if not cache_path.is_file():
        return None
    try:
        cached = pd.read_csv(cache_path, parse_dates=["date"], index_col="date")
        cached = cached.sort_index()
        cached.index.name = "date"
        if cached.empty:
            return None
        return cached
    except (OSError, ValueError, KeyError):
        return None


def fetch_market_prices(
    tickers: Optional[List[str]] = None,
    start_date: str = MARKET_START_DATE,
    cache_path: Path = MARKET_PRICES_PATH,
    session: Optional[requests.Session] = None,
    as_of_date: Optional[pd.Timestamp] = None,
    max_cache_stale_days: int = MAX_MARKET_CACHE_STALE_DAYS,
) -> Tuple[pd.DataFrame, str]:
    """Fetch daily adjusted closes for the allocation universe with bounded CSV cache fallback.

    Returns (prices_df, data_source_note). Raises RuntimeError if live fetch fails AND
    cached CSV is missing or older than `max_cache_stale_days` relative to `as_of_date`.
    """
    ticker_list = list(tickers) if tickers is not None else list(ASSET_TICKERS)
    start_dt = datetime.fromisoformat(start_date).replace(tzinfo=timezone.utc)
    end_dt = datetime.now(timezone.utc)
    period1 = int(start_dt.timestamp())
    period2 = int(end_dt.timestamp()) + 86400
    as_of_norm = _normalize_as_of_date(as_of_date)

    cached_df = _load_cached_prices(cache_path)
    fetched: Dict[str, pd.Series] = {}
    failed: List[str] = []
    stale_cache_errors: List[str] = []

    own_session = session is None
    sess = session or requests.Session()
    try:
        for ticker in ticker_list:
            try:
                fetched[ticker] = _fetch_single_yahoo_ticker(sess, ticker, period1, period2)
            except RuntimeError as exc:
                failed.append(ticker)
                print(f"  {ticker:<10} WARNING: {exc}")
                if cached_df is not None and ticker in cached_df.columns:
                    s = cached_df[ticker].dropna()
                    if not s.empty:
                        if as_of_norm is not None:
                            age_days = (as_of_norm - s.index.max()).days
                            if age_days > max_cache_stale_days:
                                stale_cache_errors.append(
                                    f"{ticker}: cached last date {s.index.max().date()} is "
                                    f"{age_days}d behind {as_of_norm.date()} (limit {max_cache_stale_days}d)"
                                )
                                continue
                        fetched[ticker] = s
    finally:
        if own_session:
            sess.close()

    if stale_cache_errors:
        raise RuntimeError(
            "Cached market price data is too stale to use as fallback:\n  - "
            + "\n  - ".join(stale_cache_errors)
        )

    missing_completely = [t for t in ticker_list if t not in fetched or fetched[t].empty]
    if missing_completely:
        raise RuntimeError(
            f"Market price data unavailable for {missing_completely} and no usable cached CSV found at '{cache_path}'."
        )

    prices_df = pd.DataFrame({t: fetched[t] for t in ticker_list}).sort_index()
    prices_df.index.name = "date"
    last_date = prices_df.index.max().strftime("%Y-%m-%d")

    if not failed:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        prices_df.round(4).to_csv(cache_path, index_label="date", date_format="%Y-%m-%d", encoding="utf-8")
        note = f"Live Yahoo Finance ({last_date})"
    else:
        note = f"Partial/Cached fallback ({', '.join(failed)} from cache; latest {last_date})"

    return prices_df, note


def fetch_move_series(
    start_date: str = MARKET_START_DATE,
    cache_path: Path = MOVE_HISTORY_PATH,
    session: Optional[requests.Session] = None,
    as_of_date: Optional[pd.Timestamp] = None,
    max_cache_stale_days: int = MAX_MARKET_CACHE_STALE_DAYS,
) -> Tuple[pd.Series, str]:
    """Fetch daily ICE BofA MOVE Index (^MOVE) from Yahoo Finance with bounded CSV cache fallback.

    Returns (move_series, note). Never raises on outage; returns an empty Series if
    both live fetch and fresh cache are unavailable so callers switch cleanly to DGS10 vol
    across the full history (avoiding mixed-scale splicing).
    """
    start_dt = datetime.fromisoformat(start_date).replace(tzinfo=timezone.utc)
    end_dt = datetime.now(timezone.utc)
    period1 = int(start_dt.timestamp())
    period2 = int(end_dt.timestamp()) + 86400
    as_of_norm = _normalize_as_of_date(as_of_date)

    own_session = session is None
    sess = session or requests.Session()
    try:
        s = _fetch_single_yahoo_ticker(sess, MOVE_TICKER, period1, period2)
        s.name = "move"
        last_date = s.index.max().strftime("%Y-%m-%d")
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"move": s.round(4)}, index=s.index).to_csv(
            cache_path, index_label="date", date_format="%Y-%m-%d", encoding="utf-8"
        )
        return s, f"Live Yahoo Finance ^MOVE ({last_date})"
    except RuntimeError as exc:
        print(f"  {MOVE_TICKER:<10} WARNING: {exc}")
        cached_df = _load_cached_prices(cache_path)
        if cached_df is not None and "move" in cached_df.columns:
            cached_s = cached_df["move"].dropna().astype("float64")
            cached_s.name = "move"
            if not cached_s.empty:
                last_ts = cached_s.index.max()
                last_date = last_ts.strftime("%Y-%m-%d")
                if as_of_norm is not None and (as_of_norm - last_ts).days > max_cache_stale_days:
                    age_days = (as_of_norm - last_ts).days
                    return (
                        pd.Series(dtype="float64", name="move"),
                        f"Fallback: DGS10 20D realized vol (cached ^MOVE stale by {age_days}d)",
                    )
                return cached_s, f"Cached ^MOVE ({last_date})"
        return pd.Series(dtype="float64", name="move"), "Fallback: DGS10 20D realized vol"
    finally:
        if own_session:
            sess.close()


def assets_over_limit(cur_w: np.ndarray, tgt_w: np.ndarray) -> np.ndarray:
    """True for each asset above twice its target AND 5+ points over it."""
    cur = np.asarray(cur_w, dtype=float)
    tgt = np.asarray(tgt_w, dtype=float)
    return (cur > ASSET_LIMIT_MULT * tgt) & (cur > tgt + ASSET_LIMIT_ADD)


def needs_rebalance(cur_w: np.ndarray, tgt_w: np.ndarray, rebal_tol: float, use_asset_limit: bool = True) -> bool:
    """The one rebalance rule, shared by every backtest and mirrored by the page's calculator."""
    drift = float(np.abs(np.asarray(cur_w) - np.asarray(tgt_w)).sum() / 2.0)
    return drift >= rebal_tol or (use_asset_limit and bool(assets_over_limit(cur_w, tgt_w).any()))


def _normalize_weights(w: Dict[str, float]) -> Dict[str, float]:
    total = sum(w.values())
    if total > 0.0:
        return {t: v / total for t, v in w.items()}
    return {t: (1.0 if t == CASH_TICKER else 0.0) for t in ASSET_TICKERS}


def compute_caution_weights(
    weights: Dict[str, float],
    credit_alarm: bool,
    regime: str,
    gld_downtrend: bool = False,
) -> Dict[str, float]:
    """Compute extra-caution weights when credit alarm is active.

    Trims up to 10% total proportionally from SPY + BTC-USD (capped at available weight).
    Routes 100% of the trimmed weight to SHY when GLD is in a 2-week downtrend
    (never adding to a falling gold trend); otherwise splits +50% SHY / +50% GLD.
    """
    out = {t: float(weights.get(t, 0.0)) for t in ASSET_TICKERS}
    if not credit_alarm or regime == "Stress / Risk-Off":
        return out

    available_core = sum(out[t] for t in CORE_RISK_TICKERS)
    if available_core <= 0.0:
        return out

    trim_total = min(CAUTION_TRIM_MAX, available_core)
    for t in CORE_RISK_TICKERS:
        share = out[t] / available_core
        out[t] = max(0.0, out[t] - trim_total * share)

    if gld_downtrend:
        out[CASH_TICKER] += trim_total
    else:
        out[CASH_TICKER] += trim_total * 0.5
        out["GLD"] += trim_total * 0.5

    return _normalize_weights(out)


def _compute_v2_weights_for_row(
    regime: str,
    downtrend_flags: Dict[str, bool],
    credit_alarm: bool,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Compute V2 target and fixed-caution weights for a single observation."""
    w = dict(REGIME_BASE_WEIGHTS.get(regime, BASE_STRATEGIC_WEIGHTS))
    for asset in RISKY_TICKERS:
        if bool(downtrend_flags.get(asset, False)):
            cut = w[asset] * 0.5
            w[asset] -= cut
            w[CASH_TICKER] += cut
    w_norm = _normalize_weights(w)
    gld_down = bool(downtrend_flags.get("GLD", False))
    w_caut = compute_caution_weights(w_norm, credit_alarm, regime, gld_downtrend=gld_down)
    return w_norm, w_caut


def compute_allocation_data(
    liq_df: pd.DataFrame,
    prices_df: pd.DataFrame,
    trend_sma_weeks: int = TREND_SMA_WEEKS,
    execution_lag_days: int = EXECUTION_LAG_DAYS,
) -> Dict[str, Any]:
    """Align prices to WALCL Wednesdays and compute V2 (40W SMA) weights + live market snapshot."""
    missing = [t for t in ASSET_TICKERS if t not in prices_df.columns]
    if missing:
        raise ValueError(f"prices_df missing required tickers: {missing}")

    dates = liq_df.index.sort_values()
    px_daily = prices_df[ASSET_TICKERS].sort_index().ffill()

    # Signal prices: Wednesday closes on WALCL dates
    px_sig = px_daily.reindex(dates, method="ffill")

    # Execution prices: Friday close (Wednesday + 2 calendar days, ffilled)
    exec_dates = dates + pd.Timedelta(days=execution_lag_days)
    px_exec = px_daily.reindex(exec_dates, method="ffill")
    px_exec.index = dates

    # Primary V2 signal: 40-week SMA with 2-week consecutive downtrend confirmation
    sma40 = px_sig.rolling(window=trend_sma_weeks, min_periods=trend_sma_weeks).mean()
    pct_vs_sma40 = ((px_sig / sma40.replace(0.0, np.nan)) - 1.0) * 100.0
    below_sma = sma40.notna() & (px_sig <= sma40)
    downtrend_2wk = (below_sma & below_sma.shift(1, fill_value=False)).fillna(False)

    # Legacy V3 helper signals (retained strictly for Strategy Ablation comparison)
    emas = [px_sig.ewm(span=span, adjust=False).mean() for span in GMMA_ALL_SPANS]
    n_short = len(GMMA_SHORT_SPANS)
    gmma_short = sum(emas[:n_short]) / float(n_short)
    gmma_long = sum(emas[n_short:]) / float(len(GMMA_LONG_SPANS))
    gmma_spread_pct = ((gmma_short / gmma_long.replace(0.0, np.nan)) - 1.0) * 100.0
    gmma_order = sum((emas[i] > emas[i + 1]).astype(float) for i in range(len(emas) - 1)) / float(len(emas) - 1)
    roc_13w_pct = px_sig.pct_change(ROC_SHORT_WEEKS) * 100.0
    roc_26w_pct = px_sig.pct_change(ROC_LONG_WEEKS) * 100.0
    vol_26w = px_sig.pct_change().rolling(VOL_LOOKBACK_WEEKS, min_periods=ROC_SHORT_WEEKS).std() * np.sqrt(52.0)
    risk_adj_mom = (0.5 * (roc_13w_pct / 100.0) + 0.5 * (roc_26w_pct / 100.0)) / vol_26w.replace(0.0, np.nan)

    target_rows: List[Dict[str, float]] = []
    caution_rows: List[Dict[str, float]] = []
    mult_rows: List[Dict[str, float]] = []
    eff_regimes: List[str] = []

    has_regime = "regime" in liq_df.columns
    has_alarm = "credit_alarm" in liq_df.columns

    for dt in dates:
        regime = str(liq_df.loc[dt, "regime"]) if has_regime and pd.notna(liq_df.loc[dt, "regime"]) else "Neutral / Chop"
        credit_alarm = bool(liq_df.loc[dt, "credit_alarm"]) if has_alarm and pd.notna(liq_df.loc[dt, "credit_alarm"]) else False
        eff_regimes.append(regime)

        dt_flags = {a: bool(downtrend_2wk.loc[dt, a]) for a in RISKY_TICKERS}
        w_norm, w_caut = _compute_v2_weights_for_row(regime, dt_flags, credit_alarm)
        target_rows.append(w_norm)
        caution_rows.append(w_caut)

        # Legacy V3 trend multiplier (ablation only)
        row_mult: Dict[str, float] = {}
        for asset in RISKY_TICKERS:
            go_raw = gmma_order.loc[dt, asset]
            go = float(go_raw) if pd.notna(go_raw) else 1.0
            r13 = roc_13w_pct.loc[dt, asset]
            r26 = roc_26w_pct.loc[dt, asset]
            if pd.notna(r13) and pd.notna(r26):
                ms = (float(r13 > 0.0) + float(r26 > 0.0)) / 2.0
            else:
                ms = 1.0
            row_mult[asset] = 0.5 * go + 0.5 * ms
        mult_rows.append(row_mult)

    target_weights = pd.DataFrame(target_rows, index=dates, columns=ASSET_TICKERS, dtype="float64")
    caution_weights = pd.DataFrame(caution_rows, index=dates, columns=ASSET_TICKERS, dtype="float64")
    trend_mult = pd.DataFrame(mult_rows, index=dates, columns=RISKY_TICKERS, dtype="float64")
    effective_regimes_s = pd.Series(eff_regimes, index=dates, name="effective_regime")
    inflection_rescued_s = pd.Series(False, index=dates, dtype=bool, name="inflection_rescued")

    # Live snapshot. Prices shown are the latest available, but trends are confirmed ONLY on
    # completed Wednesday closes, exactly as in the backtest. Wednesdays that have passed
    # since the last H.4.1 date are added so a holiday-delayed release never freezes trends.
    valid_px_dates = prices_df[ASSET_TICKERS].dropna(how="all").index
    market_as_of_date = valid_px_dates.max() if len(valid_px_dates) > 0 else dates[-1]
    px_latest_row = px_daily.loc[market_as_of_date]
    price_dates = {t: prices_df[t].last_valid_index() for t in ASSET_TICKERS}

    last_walcl_date = dates[-1]
    gap_days = (market_as_of_date - last_walcl_date).days
    extra_weds = pd.date_range(
        last_walcl_date + pd.Timedelta(days=7), market_as_of_date - pd.Timedelta(days=1), freq="7D"
    )
    px_live_weekly = px_sig
    if len(extra_weds) > 0:
        px_live_weekly = pd.concat([px_sig, px_daily.reindex(extra_weds, method="ffill")])
    trend_as_of_date = px_live_weekly.index[-1]

    live_sma40_df = px_live_weekly.rolling(window=trend_sma_weeks, min_periods=trend_sma_weeks).mean()
    live_below_df = (live_sma40_df.notna() & (px_live_weekly <= live_sma40_df)).fillna(False)
    live_down2_df = (live_below_df & live_below_df.shift(1, fill_value=False)).fillna(False)

    live_prices = px_latest_row
    live_sma40 = live_sma40_df.iloc[-1]
    live_pct_vs_sma40 = ((live_prices / live_sma40.replace(0.0, np.nan)) - 1.0) * 100.0
    live_below_1wk = live_below_df.iloc[-1]
    live_downtrend_2wk = live_down2_df.iloc[-1]
    live_roc_13w = px_live_weekly.pct_change(ROC_SHORT_WEEKS).iloc[-1] * 100.0

    latest_regime = str(liq_df.iloc[-1]["regime"]) if has_regime and pd.notna(liq_df.iloc[-1]["regime"]) else "Neutral / Chop"
    latest_alarm = bool(liq_df.iloc[-1]["credit_alarm"]) if has_alarm and pd.notna(liq_df.iloc[-1]["credit_alarm"]) else False
    live_dt_flags = {a: bool(live_downtrend_2wk[a]) for a in RISKY_TICKERS}
    live_target_w, live_caution_w = _compute_v2_weights_for_row(latest_regime, live_dt_flags, latest_alarm)

    live_snapshot: Dict[str, Any] = {
        "market_as_of_date": market_as_of_date,
        "macro_as_of_date": last_walcl_date,
        "trend_as_of_date": trend_as_of_date,
        "price_dates": price_dates,
        "macro_lag_days": max(0, int(gap_days)),
        "prices": live_prices,
        "sma40": live_sma40,
        "pct_vs_sma40": live_pct_vs_sma40,
        "below_sma_1wk": live_below_1wk,
        "downtrend_2wk": live_downtrend_2wk,
        "roc_13w_pct": live_roc_13w,
        "target_weights": live_target_w,
        "caution_weights": live_caution_w,
        "gld_downtrend": bool(live_downtrend_2wk["GLD"]),
    }

    return {
        "px_sig": px_sig,
        "px_exec": px_exec,
        "sma40": sma40,
        "pct_vs_sma40": pct_vs_sma40,
        "below_sma": below_sma,
        "downtrend_2wk": downtrend_2wk,
        "gmma_short": gmma_short,
        "gmma_long": gmma_long,
        "gmma_spread_pct": gmma_spread_pct,
        "gmma_order": gmma_order,
        "roc_13w_pct": roc_13w_pct,
        "roc_26w_pct": roc_26w_pct,
        "ret_13w_pct": roc_13w_pct,
        "risk_adj_mom": risk_adj_mom,
        "trend_mult": trend_mult,
        "effective_regimes": effective_regimes_s,
        "inflection_rescued": inflection_rescued_s,
        "target_weights": target_weights,
        "caution_weights": caution_weights,
        "live_snapshot": live_snapshot,
    }


def _simulate_lump_sum_portfolio(
    returns_df: pd.DataFrame,
    target_weights_df: pd.DataFrame,
    rebal_tol: float,
    cost_bps: float = TRADING_COST_BPS,
    rf_returns: Optional[pd.Series] = None,
    use_asset_limit: bool = True,
    tax_rate: float = 0.0,
) -> Dict[str, Any]:
    """Simulate a drift-band rebalanced portfolio indexed to 100, net of trading costs.

    With `tax_rate` > 0, realized gains (average cost, losses carried forward) are taxed at
    that one flat rate at each year end and at the final date. Gains still unsold are not taxed.

    Sharpe uses excess returns over SHY (risk-free proxy).
    Sortino uses downside semi-deviation over ALL observations (sqrt(mean(min(ex, 0)^2))).
    """
    idx = returns_df.index
    cols = ASSET_TICKERS
    val = 100.0
    cur_w = target_weights_df.iloc[0][cols].values.astype(float)
    equity = [val]
    turnover = 0.0
    rebal_events = 0
    basis = cur_w * val
    realized = 0.0

    ret_arr = returns_df[cols].fillna(0.0).values
    tgt_arr = target_weights_df[cols].values

    for i in range(1, len(idx)):
        cur_w = cur_w * (1.0 + ret_arr[i])
        step_sum = float(cur_w.sum())
        if step_sum > 0.0:
            val *= step_sum
            cur_w = cur_w / step_sum
        tgt = tgt_arr[i]
        drift = float(np.abs(cur_w - tgt).sum() / 2.0)
        if needs_rebalance(cur_w, tgt, rebal_tol, use_asset_limit):
            pre = cur_w * val
            val *= 1.0 - drift * (cost_bps / 10000.0) * 2.0
            post = tgt * val
            sold = np.maximum(pre - post, 0.0)
            frac = np.divide(sold, pre, out=np.zeros_like(pre), where=pre > 0.0)
            realized += float((frac * (pre - basis)).sum())
            basis = basis * (1.0 - frac) + np.maximum(post - pre, 0.0)
            turnover += drift
            rebal_events += 1
            cur_w = tgt.copy()
        if tax_rate > 0.0 and realized > 0.0 and (i == len(idx) - 1 or idx[i + 1].year != idx[i].year):
            keep = 1.0 - realized * tax_rate / val
            val *= keep
            basis = basis * keep
            realized = 0.0
        equity.append(val)

    eq_s = pd.Series(equity, index=idx, dtype="float64")
    dd_s = (eq_s / eq_s.cummax() - 1.0) * 100.0
    years = max((idx[-1] - idx[0]).days / 365.25, 1e-6)
    cagr_pct = ((eq_s.iloc[-1] / eq_s.iloc[0]) ** (1.0 / years) - 1.0) * 100.0
    max_dd_pct = float(dd_s.min())

    weekly_rets = eq_s.pct_change().dropna()
    if rf_returns is not None:
        rf = rf_returns.reindex(weekly_rets.index).fillna(0.0).astype(float)
    elif CASH_TICKER in returns_df.columns:
        rf = returns_df[CASH_TICKER].reindex(weekly_rets.index).fillna(0.0).astype(float)
    else:
        rf = pd.Series(0.0, index=weekly_rets.index, dtype="float64")

    excess = weekly_rets - rf
    ex_std = float(excess.std())
    sharpe = float((excess.mean() / ex_std) * np.sqrt(52.0)) if ex_std > 0.0 and np.isfinite(ex_std) else 0.0

    down_sq = np.minimum(excess.values, 0.0) ** 2
    down_dev = float(np.sqrt(np.mean(down_sq))) if len(down_sq) > 0 else 0.0
    sortino = float((excess.mean() / down_dev) * np.sqrt(52.0)) if down_dev > 0.0 and np.isfinite(down_dev) else 0.0

    calmar = float(cagr_pct / abs(max_dd_pct)) if max_dd_pct < 0.0 else 0.0
    ulcer_index = float(np.sqrt(np.mean(dd_s.values ** 2)))
    annual_turnover_pct = (turnover / years) * 100.0

    return {
        "equity_curve": eq_s,
        "drawdown_pct": dd_s,
        "cagr_pct": round(cagr_pct, 2),
        "max_dd_pct": round(max_dd_pct, 2),
        "sharpe": round(sharpe, 2),
        "sortino": round(sortino, 2),
        "calmar": round(calmar, 2),
        "ulcer_index": round(ulcer_index, 2),
        "annual_turnover_pct": round(annual_turnover_pct, 1),
        "rebal_events": int(rebal_events),
    }


def _simulate_dca_static(
    px_exec: pd.DataFrame,
    weights: Dict[str, float],
    weekly_amount: float = WEEKLY_DCA_AMOUNT,
) -> Dict[str, Any]:
    """Unrebalanced buy-and-hold DCA: buy fixed strategic weights every week; never sell."""
    idx = px_exec.index
    cols = ASSET_TICKERS
    px_arr = px_exec[cols].values.astype(float)
    w_arr = np.array([weights[c] for c in cols], dtype=float)
    shares = np.zeros(len(cols), dtype=float)
    values: List[float] = []
    contributed = 0.0

    for i in range(len(idx)):
        contributed += weekly_amount
        shares += (weekly_amount * w_arr) / px_arr[i]
        values.append(float((shares * px_arr[i]).sum()))

    val_s = pd.Series(values, index=idx, dtype="float64")
    max_dd_pct = float((val_s / val_s.cummax() - 1.0).min() * 100.0)
    total_return_pct = ((val_s.iloc[-1] / contributed) - 1.0) * 100.0 if contributed > 0.0 else 0.0
    return {
        "equity_curve": val_s,
        "ending_value": round(float(val_s.iloc[-1]), 0),
        "total_contributed": round(contributed, 0),
        "total_return_pct": round(total_return_pct, 1),
        "max_dd_pct": round(max_dd_pct, 1),
        "rebal_events": 0,
    }


def _simulate_dca_active_rebal(
    px_exec: pd.DataFrame,
    target_weights_df: pd.DataFrame,
    weekly_amount: float = WEEKLY_DCA_AMOUNT,
    rebal_tol: float = ACTIVE_REBAL_TOL,
    cost_bps: float = TRADING_COST_BPS,
) -> Dict[str, Any]:
    """Weekly deficit-first new-cash routing with a full rebalance when `needs_rebalance` fires."""
    idx = px_exec.index
    cols = ASSET_TICKERS
    px_arr = px_exec[cols].values.astype(float)
    w_arr = target_weights_df[cols].values.astype(float)
    shares = np.zeros(len(cols), dtype=float)
    values: List[float] = []
    contributed = 0.0
    rebal_events = 0

    for i in range(len(idx)):
        contributed += weekly_amount
        val_vec = shares * px_arr[i]
        total_pre = float(val_vec.sum()) + weekly_amount
        tgt_vec = total_pre * w_arr[i]

        deficits = np.maximum(0.0, tgt_vec - val_vec)
        if deficits.sum() > 0.0:
            buy_dollars = weekly_amount * (deficits / deficits.sum())
        else:
            buy_dollars = weekly_amount * w_arr[i]

        val_after = val_vec + buy_dollars
        total_after = float(val_after.sum())
        cur_w = val_after / total_after if total_after > 0.0 else w_arr[i]
        drift = float(np.abs(cur_w - w_arr[i]).sum() / 2.0)

        if needs_rebalance(cur_w, w_arr[i], rebal_tol):
            total_net = total_after * (1.0 - drift * (cost_bps / 10000.0) * 2.0)
            shares = (total_net * w_arr[i]) / px_arr[i]
            rebal_events += 1
        else:
            shares = shares + buy_dollars / px_arr[i]

        values.append(float((shares * px_arr[i]).sum()))

    val_s = pd.Series(values, index=idx, dtype="float64")
    max_dd_pct = float((val_s / val_s.cummax() - 1.0).min() * 100.0)
    total_return_pct = ((val_s.iloc[-1] / contributed) - 1.0) * 100.0 if contributed > 0.0 else 0.0
    return {
        "equity_curve": val_s,
        "ending_value": round(float(val_s.iloc[-1]), 0),
        "total_contributed": round(contributed, 0),
        "total_return_pct": round(total_return_pct, 1),
        "max_dd_pct": round(max_dd_pct, 1),
        "rebal_events": int(rebal_events),
    }


def _build_ablation_weights(
    liq_df: pd.DataFrame,
    alloc_data: Dict[str, Any],
    valid_idx: pd.Index,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Build fair benchmark weight series for Pure Price (40W SMA) and Legacy V3 (GMMA+ROC)."""
    downtrend_2wk: pd.DataFrame = alloc_data["downtrend_2wk"]
    trend_mult: pd.DataFrame = alloc_data["trend_mult"]
    risk_adj_mom: pd.DataFrame = alloc_data["risk_adj_mom"]
    has_alarm = "credit_alarm" in liq_df.columns

    pure_sma40_rows: List[Dict[str, float]] = []
    legacy_v3_rows: List[Dict[str, float]] = []

    for dt in valid_idx:
        regime = str(liq_df.loc[dt, "regime"]) if "regime" in liq_df.columns else "Neutral / Chop"
        credit_alarm = bool(liq_df.loc[dt, "credit_alarm"]) if has_alarm and pd.notna(liq_df.loc[dt, "credit_alarm"]) else False

        # Pure Price (40W SMA only, NO liquidity — identical trend rule & 15% drift band)
        w_pure = dict(BASE_STRATEGIC_WEIGHTS)
        for a in RISKY_TICKERS:
            if bool(downtrend_2wk.loc[dt, a]):
                cut = w_pure[a] * 0.5
                w_pure[a] -= cut
                w_pure[CASH_TICKER] += cut
        pure_sma40_rows.append(_normalize_weights(w_pure))

        # Legacy V3: Liquidity base + GMMA/ROC multiplier + Top-2 Leader Rotation (10% drift)
        base_v3 = dict(REGIME_BASE_WEIGHTS.get(regime, BASE_STRATEGIC_WEIGHTS))
        w_v3 = dict(base_v3)
        leaders: List[str] = []
        for a in RISKY_TICKERS:
            mult = float(trend_mult.loc[dt, a])
            cut = w_v3[a] * (1.0 - mult)
            w_v3[a] -= cut
            w_v3[CASH_TICKER] += cut
            if mult >= LEADER_MULT_THRESHOLD:
                leaders.append(a)
        if leaders and regime != "Stress / Risk-Off" and not credit_alarm:
            scores: Dict[str, float] = {}
            for a in leaders:
                ram = risk_adj_mom.loc[dt, a]
                if pd.notna(ram) and float(ram) > 0.0:
                    scores[a] = float(ram)
            if scores:
                top = sorted(scores, key=scores.get, reverse=True)[:LEADER_TOP_N]
                extra_cash = max(0.0, w_v3[CASH_TICKER] - base_v3[CASH_TICKER])
                redeploy = extra_cash * LEADER_REDEPLOY_FRAC
                if redeploy > 0.0:
                    for a in top:
                        add = min(redeploy / float(len(top)), LEADER_CAP_ADD)
                        w_v3[a] += add
                        w_v3[CASH_TICKER] -= add
        legacy_v3_rows.append(_normalize_weights(w_v3))

    return (
        pd.DataFrame(pure_sma40_rows, index=valid_idx, columns=ASSET_TICKERS, dtype="float64"),
        pd.DataFrame(legacy_v3_rows, index=valid_idx, columns=ASSET_TICKERS, dtype="float64"),
    )


def _comparison_row(name: str, metrics: Dict[str, Any], is_winner: bool = False) -> Dict[str, Any]:
    return {
        "name": name,
        "cagr_pct": metrics["cagr_pct"],
        "max_dd_pct": metrics["max_dd_pct"],
        "calmar": metrics["calmar"],
        "sharpe": metrics["sharpe"],
        "sortino": metrics["sortino"],
        "ulcer_index": metrics["ulcer_index"],
        "rebal_events": metrics["rebal_events"],
        "annual_turnover_pct": metrics["annual_turnover_pct"],
        "is_winner": is_winner,
    }


def _mark_dynamic_winner(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Mark the winner dynamically by highest Sharpe, tie-break lowest |Max DD|."""
    if not rows:
        return rows
    best_idx = max(
        range(len(rows)),
        key=lambda i: (float(rows[i]["sharpe"]), -abs(float(rows[i]["max_dd_pct"]))),
    )
    out: List[Dict[str, Any]] = []
    for i, row in enumerate(rows):
        copy = dict(row)
        copy["is_winner"] = (i == best_idx)
        out.append(copy)
    return out


def run_point_in_time_backtest(
    liq_df: pd.DataFrame,
    alloc_data: Dict[str, Any],
) -> Dict[str, Any]:
    """Run approximate point-in-time backtest (Wed signal -> Fri close, net 10 bps).

    Primary `dynamic` strategy is V2 with default-on fixed Credit Alarm caution weights
    (15% drift band). Comparisons are scored dynamically by Sharpe (tie-break: Max DD).
    """
    px_exec: pd.DataFrame = alloc_data["px_exec"]
    sma40: pd.DataFrame = alloc_data["sma40"]
    caution_weights: pd.DataFrame = alloc_data["caution_weights"]
    target_weights: pd.DataFrame = alloc_data["target_weights"]

    valid_mask = (
        liq_df["regime"].notna()
        & sma40[RISKY_TICKERS].notna().all(axis=1)
        & px_exec[ASSET_TICKERS].notna().all(axis=1)
    )
    valid_idx = liq_df.index[valid_mask]
    if len(valid_idx) < 4:
        raise ValueError(f"Insufficient overlapping history for backtest ({len(valid_idx)} weeks).")

    px_sub = px_exec.loc[valid_idx, ASSET_TICKERS]
    rets_sub = px_sub.pct_change().fillna(0.0)
    rf_sub = rets_sub[CASH_TICKER]

    w_dyn_sub = caution_weights.loc[valid_idx, ASSET_TICKERS]
    w_dyn_nocaut_sub = target_weights.loc[valid_idx, ASSET_TICKERS]
    w_static_sub = pd.DataFrame(
        [BASE_STRATEGIC_WEIGHTS] * len(valid_idx),
        index=valid_idx,
        columns=ASSET_TICKERS,
        dtype="float64",
    )
    w_pure_sma40_sub, w_legacy_v3_sub = _build_ablation_weights(liq_df, alloc_data, valid_idx)
    reg_sub = liq_df.loc[valid_idx, "regime"].astype(str)

    dynamic_bt = _simulate_lump_sum_portfolio(
        rets_sub, w_dyn_sub, rebal_tol=DYNAMIC_REBAL_TOL, cost_bps=TRADING_COST_BPS, rf_returns=rf_sub
    )
    dynamic_no_caution_bt = _simulate_lump_sum_portfolio(
        rets_sub, w_dyn_nocaut_sub, rebal_tol=DYNAMIC_REBAL_TOL, cost_bps=TRADING_COST_BPS, rf_returns=rf_sub
    )
    static_bt = _simulate_lump_sum_portfolio(
        rets_sub, w_static_sub, rebal_tol=STATIC_REBAL_TOL, cost_bps=TRADING_COST_BPS, rf_returns=rf_sub
    )
    pure_sma40_bt = _simulate_lump_sum_portfolio(
        rets_sub, w_pure_sma40_sub, rebal_tol=V2_SMA40_REBAL_TOL, cost_bps=TRADING_COST_BPS, rf_returns=rf_sub
    )
    legacy_v3_bt = _simulate_lump_sum_portfolio(
        rets_sub, w_legacy_v3_sub, rebal_tol=V3_LEGACY_REBAL_TOL, cost_bps=TRADING_COST_BPS, rf_returns=rf_sub, use_asset_limit=False
    )

    dca_active = _simulate_dca_active_rebal(
        px_sub, w_dyn_sub, weekly_amount=WEEKLY_DCA_AMOUNT, rebal_tol=DYNAMIC_REBAL_TOL, cost_bps=TRADING_COST_BPS
    )
    dca_static_rebal = _simulate_dca_active_rebal(
        px_sub, w_static_sub, weekly_amount=WEEKLY_DCA_AMOUNT, rebal_tol=STATIC_REBAL_TOL, cost_bps=TRADING_COST_BPS
    )
    dca_static_bh = _simulate_dca_static(px_sub, BASE_STRATEGIC_WEIGHTS, weekly_amount=WEEKLY_DCA_AMOUNT)

    raw_comparison: List[Dict[str, Any]] = [
        _comparison_row("This system (liquidity + trend)", dynamic_bt),
        _comparison_row("Earlier version (retired)", legacy_v3_bt),
        _comparison_row("Trend only (no liquidity)", pure_sma40_bt),
        _comparison_row("Fixed mix (45/15/15/10/15)", static_bt),
    ]
    model_comparison = _mark_dynamic_winner(raw_comparison)

    # Stress & Reality Checks: Recent 5Y, 50 bps High Friction, Ex-BTC
    recent_5y: Optional[Dict[str, Any]] = None
    mask_2022 = valid_idx >= "2022-01-01"
    if int(mask_2022.sum()) >= 52:
        r_idx = valid_idx[mask_2022]
        r_label = f"{r_idx[0].strftime('%Y-%m-%d')} to {r_idx[-1].strftime('%Y-%m-%d')} ({len(r_idx)} wks)"
    elif len(valid_idx) >= 52:
        r_idx = valid_idx[len(valid_idx) // 2 :]
        r_label = f"2nd Half: {r_idx[0].strftime('%Y-%m-%d')} to {r_idx[-1].strftime('%Y-%m-%d')} ({len(r_idx)} wks)"
    else:
        r_idx = pd.DatetimeIndex([])
        r_label = ""

    if len(r_idx) >= 52:
        r_sub = rets_sub.loc[r_idx]
        rf_r = rf_sub.loc[r_idx]
        recent_5y = {
            "label": r_label,
            "v2": _comparison_row(
                "This system",
                _simulate_lump_sum_portfolio(r_sub, w_dyn_sub.loc[r_idx], DYNAMIC_REBAL_TOL, TRADING_COST_BPS, rf_r),
            ),
            "legacy_v3": _comparison_row(
                "Earlier version (retired)",
                _simulate_lump_sum_portfolio(r_sub, w_legacy_v3_sub.loc[r_idx], V3_LEGACY_REBAL_TOL, TRADING_COST_BPS, rf_r, False),
            ),
            "pure_sma40": _comparison_row(
                "Trend only",
                _simulate_lump_sum_portfolio(r_sub, w_pure_sma40_sub.loc[r_idx], V2_SMA40_REBAL_TOL, TRADING_COST_BPS, rf_r),
            ),
            "static": _comparison_row(
                "Fixed mix",
                _simulate_lump_sum_portfolio(r_sub, w_static_sub.loc[r_idx], STATIC_REBAL_TOL, TRADING_COST_BPS, rf_r),
            ),
        }

    high_friction_50bps = {
        "cost_bps": HIGH_FRICTION_BPS,
        "v2": _comparison_row(
            "This system",
            _simulate_lump_sum_portfolio(rets_sub, w_dyn_sub, DYNAMIC_REBAL_TOL, HIGH_FRICTION_BPS, rf_sub),
        ),
        "legacy_v3": _comparison_row(
            "Earlier version (retired)",
            _simulate_lump_sum_portfolio(rets_sub, w_legacy_v3_sub, V3_LEGACY_REBAL_TOL, HIGH_FRICTION_BPS, rf_sub, False),
        ),
        "static": _comparison_row(
            "Fixed mix",
            _simulate_lump_sum_portfolio(rets_sub, w_static_sub, STATIC_REBAL_TOL, HIGH_FRICTION_BPS, rf_sub),
        ),
    }

    w_dyn_nobtc = w_dyn_sub.copy()
    w_dyn_nobtc[CASH_TICKER] += w_dyn_nobtc["BTC-USD"]
    w_dyn_nobtc["BTC-USD"] = 0.0
    w_sta_nobtc = w_static_sub.copy()
    w_sta_nobtc[CASH_TICKER] += w_sta_nobtc["BTC-USD"]
    w_sta_nobtc["BTC-USD"] = 0.0
    ex_btc = {
        "v2": _comparison_row(
            "This system",
            _simulate_lump_sum_portfolio(rets_sub, w_dyn_nobtc, DYNAMIC_REBAL_TOL, TRADING_COST_BPS, rf_sub),
        ),
        "static": _comparison_row(
            "Fixed mix",
            _simulate_lump_sum_portfolio(rets_sub, w_sta_nobtc, STATIC_REBAL_TOL, TRADING_COST_BPS, rf_sub),
        ),
    }

    after_tax = {
        rate: {
            "v2": _simulate_lump_sum_portfolio(
                rets_sub, w_dyn_sub, DYNAMIC_REBAL_TOL, TRADING_COST_BPS, rf_sub, tax_rate=rate
            ),
            "static": _simulate_lump_sum_portfolio(
                rets_sub, w_static_sub, STATIC_REBAL_TOL, TRADING_COST_BPS, rf_sub, tax_rate=rate
            ),
        }
        for rate in TAX_RATES
    }

    # 13-week forward return matrix by confirmed regime
    fwd_13w = px_sub.pct_change(13).shift(-13) * 100.0
    regime_matrix: List[Dict[str, Any]] = []
    for rname in REGIME_ORDER:
        sub = fwd_13w.loc[reg_sub == rname].dropna(how="all")
        if sub.empty:
            continue
        asset_stats: Dict[str, Dict[str, Optional[float]]] = {}
        for ticker in ASSET_TICKERS:
            col_vals = sub[ticker].dropna()
            if col_vals.empty:
                asset_stats[ticker] = {"mean": None, "p10": None}
            else:
                asset_stats[ticker] = {
                    "mean": round(float(col_vals.mean()), 1),
                    "p10": round(float(col_vals.quantile(0.10)), 1),
                }
        regime_matrix.append(
            {
                "regime": rname,
                "count": int(sub[ASSET_TICKERS[0]].notna().sum()),
                "assets": asset_stats,
            }
        )

    return {
        "start_date": valid_idx[0].strftime("%Y-%m-%d"),
        "end_date": valid_idx[-1].strftime("%Y-%m-%d"),
        "weeks": int(len(valid_idx)),
        "cost_bps": TRADING_COST_BPS,
        "rebal_tol_pct": int(round(ACTIVE_REBAL_TOL * 100)),
        "static": static_bt,
        "dynamic": dynamic_bt,
        "dynamic_no_caution": dynamic_no_caution_bt,
        "v2_sma40": dynamic_bt,
        "pure_sma40": pure_sma40_bt,
        "legacy_v3": legacy_v3_bt,
        "dca_static": dca_static_bh,
        "dca_static_bh": dca_static_bh,
        "dca_static_rebal": dca_static_rebal,
        "dca_active": dca_active,
        "model_comparison": model_comparison,
        "stress_checks": {
            "recent_5y": recent_5y,
            "high_friction_50bps": high_friction_50bps,
            "ex_btc": ex_btc,
        },
        "after_tax": after_tax,
        "regime_matrix": regime_matrix,
        "regimes": reg_sub,
    }


def build_weekly_action_ticket(
    liq_df: pd.DataFrame,
    alloc_data: Dict[str, Any],
    data_source_note: str = "",
    as_of_date: Optional[pd.Timestamp] = None,
) -> Dict[str, Any]:
    """Build the weekly ticket: targets, plain-English reasons, and any reason to block orders."""
    latest_dt = liq_df.index[-1]
    latest_liq = liq_df.iloc[-1]
    live = alloc_data["live_snapshot"]

    regime = str(latest_liq["regime"])
    regime_weeks = int(latest_liq["regime_weeks"]) if "regime_weeks" in liq_df.columns and pd.notna(latest_liq["regime_weeks"]) else 1
    regime_changed = bool(latest_liq["regime_changed"]) if "regime_changed" in liq_df.columns and pd.notna(latest_liq["regime_changed"]) else False
    credit_alarm = bool(latest_liq["credit_alarm"]) if "credit_alarm" in liq_df.columns and pd.notna(latest_liq["credit_alarm"]) else False
    is_provisional = bool(latest_liq["is_provisional"]) if "is_provisional" in liq_df.columns and pd.notna(latest_liq["is_provisional"]) else False
    provisional_weeks = int(liq_df["is_provisional"].sum()) if "is_provisional" in liq_df.columns else 0

    macro_as_of_date = live["macro_as_of_date"].strftime("%Y-%m-%d")
    market_as_of_date = live["market_as_of_date"].strftime("%Y-%m-%d")
    trend_as_of_date = live["trend_as_of_date"].strftime("%Y-%m-%d")
    macro_lag_days = int(live["macro_lag_days"])

    # Freshness is judged on the OLDEST price: Bitcoin trades at weekends and must never
    # make old stock, gold or bond prices look current.
    as_of = _normalize_as_of_date(as_of_date)
    if as_of is None:
        as_of = live["market_as_of_date"]
    price_dates = live["price_dates"]
    oldest_price_date = min(price_dates.values())
    block_reasons = [
        f"{t} price is {(as_of - d).days} days old (last {d.strftime('%Y-%m-%d')})"
        for t, d in price_dates.items()
        if (as_of - d).days > MAX_PRICE_AGE_DAYS
    ]
    macro_is_stale = macro_lag_days > WALCL_WARN_STALE_DAYS
    gld_downtrend = bool(live["gld_downtrend"])

    alarm_reasons: List[str] = []
    ccc_val = latest_liq.get("ccc_oas_pct")
    if pd.notna(ccc_val) and float(ccc_val) >= 10.0:
        alarm_reasons.append(f"CCC junk OAS at {float(ccc_val):.2f}% (≥10% stress)")
    sofr_diff = latest_liq.get("sofr_effr_bps")
    if pd.notna(sofr_diff) and float(sofr_diff) >= 15.0:
        alarm_reasons.append(f"SOFR−EFFR at {float(sofr_diff):+.1f} bps (≥+15 bps stress)")

    live_prices = live["prices"]
    live_sma40 = live["sma40"]
    live_pct_vs = live["pct_vs_sma40"]
    live_below_1wk = live["below_sma_1wk"]
    live_down_2wk = live["downtrend_2wk"]
    live_roc_13w = live["roc_13w_pct"]
    target_w_map = live["target_weights"]
    caution_w_map = live["caution_weights"]

    active_cash_target = float(caution_w_map[CASH_TICKER] if credit_alarm else target_w_map[CASH_TICKER])
    rebal_tol_pct = int(round(ACTIVE_REBAL_TOL * 100))

    plain_regime = {
        "Expansion (Risk-On)": "Liquidity is growing",
        "Neutral / Chop": "Liquidity is mixed",
        "Contraction (Headwind)": "Liquidity is shrinking",
        "Stress / Risk-Off": "Markets are under stress",
    }.get(regime, regime)
    if (
        regime == "Stress / Risk-Off"
        or (regime == "Contraction (Headwind)" and credit_alarm)
        or active_cash_target >= 0.50
    ):
        action_status, action_level = "DEFENSIVE TARGETS", "alert"
    elif regime == "Expansion (Risk-On)":
        action_status, action_level = "GROWTH TARGETS", "deploy"
    else:
        action_status, action_level = "BALANCED TARGETS", "hold"
    if block_reasons:
        action_status = "BLOCKED: DO NOT TRADE"
    action_headline = f"{plain_regime} (week {regime_weeks}): {action_status.split(':')[0].lower()}"
    down_all = [t for t in RISKY_TICKERS if bool(live_down_2wk[t])]
    action_summary = f"Short Treasuries (SHY) target: {active_cash_target * 100.0:.1f}%. "
    if down_all:
        action_summary += f"Falling, so their targets are halved: {', '.join(down_all)}. "
    action_summary += (
        f"You only sell when your whole portfolio is {rebal_tol_pct}% or more off target, or when one "
        f"asset is above twice its target and at least {ASSET_LIMIT_ADD * 100:.0f} points over it."
    )

    assets: List[Dict[str, Any]] = []
    for ticker in ASSET_TICKERS:
        cfg = ASSET_CONFIG[ticker]
        price = live_prices[ticker]
        sma_val = live_sma40[ticker]
        pct_vs = live_pct_vs[ticker]
        r13 = live_roc_13w[ticker]
        tgt_w = float(target_w_map[ticker])
        caut_w = float(caution_w_map[ticker])

        if ticker == CASH_TICKER:
            trend_label = "Low risk"
            is_down = False
            is_watch = False
            note = "Holds whatever the other targets give up"
        else:
            is_down = bool(live_down_2wk[ticker])
            is_watch = bool(live_below_1wk[ticker]) and not is_down
            if is_down:
                trend_label = "Falling"
                note = "At or below its average on the last two Wednesday closes, so its target is halved. A buy only tops up to that smaller target"
            elif is_watch:
                trend_label = "Watch"
                note = "One Wednesday below its average. Full target unless next week confirms"
            else:
                trend_label = "Rising"
                note = "Full target"

        assets.append(
            {
                "ticker": ticker,
                "label": cfg["label"],
                "role": cfg["role"],
                "price": None if pd.isna(price) else float(price),
                "price_date": price_dates[ticker].strftime("%Y-%m-%d"),
                "sma40": None if pd.isna(sma_val) else float(sma_val),
                "pct_vs_sma40": None if pd.isna(pct_vs) else float(pct_vs),
                "downtrend_2wk": is_down,
                "watch_1wk": is_watch,
                "roc_13w_pct": None if pd.isna(r13) else float(r13),
                "trend_label": trend_label,
                "target_weight": round(tgt_w, 4),
                "caution_weight": round(caut_w, 4),
                "action_note": note,
            }
        )

    return {
        "as_of_date": market_as_of_date,
        "macro_as_of_date": macro_as_of_date,
        "market_as_of_date": market_as_of_date,
        "trend_as_of_date": trend_as_of_date,
        "oldest_price_date": oldest_price_date.strftime("%Y-%m-%d"),
        "block_reasons": block_reasons,
        "macro_lag_days": macro_lag_days,
        "macro_is_stale": macro_is_stale,
        "is_provisional": is_provisional,
        "provisional_weeks": provisional_weeks,
        "rebal_tol_pct": rebal_tol_pct,
        "gld_downtrend": gld_downtrend,
        "regime": regime,
        "effective_regime": regime,
        "inflection_rescued": False,
        "regime_weeks": regime_weeks,
        "regime_changed": regime_changed,
        "credit_alarm": credit_alarm,
        "credit_alarm_reasons": alarm_reasons,
        "action_status": action_status,
        "action_level": action_level,
        "action_headline": action_headline,
        "action_summary": action_summary,
        "data_source_note": data_source_note,
        "assets": assets,
    }


def append_ticket_log(ticket: Dict[str, Any], built_utc: str, output_path: Path = TICKET_LOG_PATH) -> None:
    """Append the ticket exactly as shown, so live advice can be checked against results later."""
    use_caution = bool(ticket["credit_alarm"])
    row: Dict[str, Any] = {
        "built_utc": built_utc,
        "macro_date": ticket["macro_as_of_date"],
        "trend_date": ticket["trend_as_of_date"],
        "oldest_price_date": ticket["oldest_price_date"],
        "regime": ticket["regime"],
        "regime_weeks": ticket["regime_weeks"],
        "credit_alarm": use_caution,
        "status": ticket["action_status"],
        "block_reasons": "; ".join(ticket["block_reasons"]),
    }
    for a in ticket["assets"]:
        safe = a["ticker"].lower().replace("-", "_")
        row[f"{safe}_price"] = None if a["price"] is None else round(a["price"], 4)
        row[f"{safe}_target_pct"] = round((a["caution_weight"] if use_caution else a["target_weight"]) * 100.0, 2)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(
        output_path, mode="a", header=not output_path.is_file(), index=False, encoding="utf-8"
    )


def export_allocation_history(
    liq_df: pd.DataFrame,
    alloc_data: Dict[str, Any],
    backtest: Dict[str, Any],
    output_path: Path = ALLOCATION_HISTORY_PATH,
) -> None:
    """Export weekly V2 allocation signals, weights, and backtest equity curves to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    idx = liq_df.index
    out = pd.DataFrame(index=idx)
    out.index.name = "date"
    out["regime"] = liq_df["regime"]
    if "credit_alarm" in liq_df.columns:
        out["credit_alarm"] = liq_df["credit_alarm"].astype(bool)

    for ticker in ASSET_TICKERS:
        safe = ticker.lower().replace("-", "_")
        out[f"{safe}_price"] = alloc_data["px_sig"][ticker].round(4)
        out[f"{safe}_sma40"] = alloc_data["sma40"][ticker].round(4)
        out[f"{safe}_pct_vs_sma40"] = alloc_data["pct_vs_sma40"][ticker].round(2)
        if ticker != CASH_TICKER:
            out[f"{safe}_downtrend_2wk"] = alloc_data["downtrend_2wk"][ticker].astype(bool)
        out[f"{safe}_target_w"] = (alloc_data["target_weights"][ticker] * 100.0).round(2)
        out[f"{safe}_caution_w"] = (alloc_data["caution_weights"][ticker] * 100.0).round(2)

    out["bt_dynamic_eq"] = backtest["dynamic"]["equity_curve"].reindex(idx).round(2)
    out["bt_static_eq"] = backtest["static"]["equity_curve"].reindex(idx).round(2)
    out["bt_dynamic_dd_pct"] = backtest["dynamic"]["drawdown_pct"].reindex(idx).round(2)
    out["bt_static_dd_pct"] = backtest["static"]["drawdown_pct"].reindex(idx).round(2)

    out.to_csv(output_path, index_label="date", date_format="%Y-%m-%d", encoding="utf-8")


def _regime_spans(regimes: pd.Series) -> List[Tuple[pd.Timestamp, pd.Timestamp, str]]:
    """Collapse consecutive equal regime dates into (start, end, regime) spans."""
    spans: List[Tuple[pd.Timestamp, pd.Timestamp, str]] = []
    if regimes.empty:
        return spans
    cur_reg = str(regimes.iloc[0])
    start_dt = regimes.index[0]
    prev_dt = start_dt
    for dt, reg in regimes.iloc[1:].items():
        r = str(reg)
        if r != cur_reg:
            spans.append((start_dt, prev_dt, cur_reg))
            cur_reg = r
            start_dt = dt
        prev_dt = dt
    spans.append((start_dt, prev_dt, cur_reg))
    return spans


def build_backtest_figure(backtest: Dict[str, Any]) -> go.Figure:
    """Create the 2-panel dark-themed Growth of $100 & Drawdown Plotly figure."""
    dyn = backtest["dynamic"]
    sta = backtest["static"]
    dyn_eq = dyn["equity_curve"]
    sta_eq = sta["equity_curve"]
    dyn_dd = dyn["drawdown_pct"]
    sta_dd = sta["drawdown_pct"]
    regimes = backtest["regimes"]

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.09,
        row_heights=[0.65, 0.35],
        subplot_titles=(
            (
                f"Growth of $100, before tax: "
                f"This system {dyn['cagr_pct']:.1f}%/yr vs "
                f"Fixed mix {sta['cagr_pct']:.1f}%/yr"
            ),
            (
                f"Drop from peak (%): "
                f"This system {dyn['max_dd_pct']:.1f}% vs Fixed mix {sta['max_dd_pct']:.1f}%"
            ),
        ),
    )

    band_colors = {
        "Expansion (Risk-On)": "rgba(16, 185, 129, 0.08)",
        "Stress / Risk-Off": "rgba(239, 68, 68, 0.11)",
    }
    for start_dt, end_dt, reg_name in _regime_spans(regimes):
        fill = band_colors.get(reg_name)
        if fill:
            end_pad = end_dt + pd.Timedelta(days=7)
            fig.add_vrect(
                x0=start_dt,
                x1=end_pad,
                fillcolor=fill,
                line_width=0,
                layer="below",
                row=1,
                col=1,
            )

    fig.add_trace(
        go.Scatter(
            x=dyn_eq.index,
            y=dyn_eq,
            mode="lines",
            name="This system",
            line=dict(color="#38bdf8", width=2.4),
            hovertemplate="%{x|%Y-%m-%d}<br>This system: $%{y:.1f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=sta_eq.index,
            y=sta_eq,
            mode="lines",
            name="Fixed mix",
            line=dict(color="#94a3b8", width=1.9, dash="dash"),
            hovertemplate="%{x|%Y-%m-%d}<br>Fixed mix: $%{y:.1f}<extra></extra>",
        ),
        row=1,
        col=1,
    )

    fig.add_hline(y=0, line_width=1, line_color="#475569", row=2, col=1)
    fig.add_trace(
        go.Scatter(
            x=dyn_dd.index,
            y=dyn_dd,
            mode="lines",
            name="This system drop",
            fill="tozeroy",
            fillcolor="rgba(56, 189, 248, 0.16)",
            line=dict(color="#38bdf8", width=1.8),
            showlegend=False,
            hovertemplate="%{x|%Y-%m-%d}<br>This system: %{y:.1f}%<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=sta_dd.index,
            y=sta_dd,
            mode="lines",
            name="Fixed mix drop",
            line=dict(color="#f59e0b", width=1.6, dash="dot"),
            showlegend=False,
            hovertemplate="%{x|%Y-%m-%d}<br>Fixed mix: %{y:.1f}%<extra></extra>",
        ),
        row=2,
        col=1,
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0f172a",
        plot_bgcolor="#0b1220",
        height=620,
        margin=dict(l=54, r=32, t=72, b=38),
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.05,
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
    fig.update_yaxes(gridcolor="rgba(148, 163, 184, 0.12)", zeroline=False)
    fig.update_yaxes(title_text="Value ($)", type="log", row=1, col=1)
    fig.update_yaxes(title_text="DD (%)", row=2, col=1)

    for ann in fig.layout.annotations:
        ann.font.size = 13
        ann.font.color = "#cbd5e1"

    return fig


def _simulate_buy_only_dca(
    risk_px: pd.Series,
    cash_px: pd.Series,
    is_buy: pd.Series,
    weekly_amount: float = WEEKLY_DCA_AMOUNT,
) -> Dict[str, Any]:
    """Simulate buy-only (never-sell) weekly DCA: park in SHY on Red, deploy all parked cash on Green."""
    risk_sh = 0.0
    cash_sh = 0.0
    contrib = 0.0
    vals: List[float] = []
    for i in range(len(risk_px)):
        contrib += weekly_amount
        rp = float(risk_px.iloc[i])
        cp = float(cash_px.iloc[i])
        if bool(is_buy.iloc[i]):
            deploy = weekly_amount + cash_sh * cp
            cash_sh = 0.0
            risk_sh += deploy / rp
        else:
            cash_sh += weekly_amount / cp
        vals.append(risk_sh * rp + cash_sh * cp)
    s = pd.Series(vals, index=risk_px.index, dtype="float64")
    max_dd_pct = float((s / s.cummax() - 1.0).min() * 100.0) if not s.empty else 0.0
    total_return_pct = ((float(s.iloc[-1]) / contrib) - 1.0) * 100.0 if contrib > 0.0 else 0.0
    return {
        "ending_value": round(float(s.iloc[-1]), 0),
        "total_contributed": round(contrib, 0),
        "total_return_pct": round(total_return_pct, 1),
        "max_dd_pct": round(max_dd_pct, 1),
    }


def _binary_spans(
    is_buy: pd.Series,
    end_extend: Optional[pd.Timestamp] = None,
) -> List[Tuple[pd.Timestamp, pd.Timestamp, bool]]:
    """Collapse consecutive boolean signal dates into (start, end, is_buy) spans."""
    spans: List[Tuple[pd.Timestamp, pd.Timestamp, bool]] = []
    if is_buy.empty:
        return spans
    cur = bool(is_buy.iloc[0])
    start_dt = is_buy.index[0]
    for dt, val in is_buy.iloc[1:].items():
        b = bool(val)
        if b != cur:
            spans.append((start_dt, dt, cur))
            cur = b
            start_dt = dt
    last_dt = is_buy.index[-1]
    if end_extend is not None and end_extend > last_dt:
        final_end = end_extend
    else:
        final_end = last_dt + pd.Timedelta(days=7)
    spans.append((start_dt, final_end, cur))
    return spans


SIGNAL_EMA_WEEKS = 6
SIGNAL_BUY_THRESHOLD = 48.0
SIGNAL_PAUSE_THRESHOLD = 42.0
CREDIT_ALARM_SUSTAINED_WEEKS = 3


def compute_binary_signal(
    liq_df: pd.DataFrame,
    prices_df: pd.DataFrame,
) -> Dict[str, Any]:
    """Compute the symmetric 10-year buy-only binary signal: BUY RISK vs DON'T BUY (PARK CASH).

    Uses ONLY the symmetric 10-year 6-week EMA of the Broad Liquidity Score so historical
    backtests and live signals obey the exact same rule:
      - Enters BUY RISK (Green) at >= 48, pauses (Red) below < 42.
      - Tactical Credit Stress (`CCC >= 10%` or `SOFR-EFFR >= +15 bps`) is reported as an
        informational Credit Watch only and does NOT override the Green/Red signal.
    """
    dates = liq_df.index.sort_values()
    comp_s = liq_df.loc[dates, "composite"].astype(float)
    smooth_s = comp_s.ewm(span=SIGNAL_EMA_WEEKS, adjust=False).mean()
    smooth_s.name = "smooth_score"

    has_alarm = "credit_alarm" in liq_df.columns
    alarm_s = (
        liq_df.loc[dates, "credit_alarm"].fillna(False).astype(bool)
        if has_alarm
        else pd.Series(False, index=dates, dtype=bool)
    )
    sustained_alarm_s = (
        alarm_s.rolling(CREDIT_ALARM_SUSTAINED_WEEKS, min_periods=CREDIT_ALARM_SUSTAINED_WEEKS)
        .min()
        .fillna(0)
        .astype(bool)
    )
    sustained_alarm_s.name = "sustained_credit_alarm"

    states: List[bool] = []
    cur_state = bool(pd.notna(smooth_s.iloc[0]) and float(smooth_s.iloc[0]) >= SIGNAL_BUY_THRESHOLD)
    for dt in dates:
        v = smooth_s.loc[dt]
        if pd.notna(v):
            vf = float(v)
            if cur_state and vf < SIGNAL_PAUSE_THRESHOLD:
                cur_state = False
            elif (not cur_state) and vf >= SIGNAL_BUY_THRESHOLD:
                cur_state = True
        states.append(cur_state)

    is_buy_series = pd.Series(states, index=dates, dtype=bool, name="is_buy")
    is_buy_now = bool(is_buy_series.iloc[-1])

    streak_weeks = 0
    streak_start_dt = dates[-1]
    for dt in reversed(dates):
        if bool(is_buy_series.loc[dt]) == is_buy_now:
            streak_weeks += 1
            streak_start_dt = dt
        else:
            break
    streak_start_date = streak_start_dt.strftime("%Y-%m-%d")

    latest = liq_df.loc[dates[-1]]
    comp = float(comp_s.iloc[-1]) if pd.notna(comp_s.iloc[-1]) else np.nan
    smooth_now = float(smooth_s.iloc[-1]) if pd.notna(smooth_s.iloc[-1]) else np.nan
    ccc_val = latest.get("ccc_oas_pct")
    sofr_val = latest.get("sofr_effr_bps")
    regime_now = str(latest["regime"])
    alarm_now = bool(alarm_s.iloc[-1])
    sustained_alarm_now = bool(sustained_alarm_s.iloc[-1])
    is_provisional = bool(latest["is_provisional"]) if pd.notna(latest.get("is_provisional")) else False
    provisional_weeks = int(liq_df["is_provisional"].sum()) if "is_provisional" in liq_df.columns else 0

    credit_parts: List[str] = []
    if pd.notna(ccc_val):
        credit_parts.append(f"Junk bonds (CCC) {float(ccc_val):.1f}%")
    if pd.notna(sofr_val):
        credit_parts.append(f"SOFR−EFFR {float(sofr_val):+.1f} bps")
    base_credit_detail = " · ".join(credit_parts) if credit_parts else "No active credit-watch alert"
    credit_watch = base_credit_detail
    if sustained_alarm_now:
        credit_detail = f"{base_credit_detail} — elevated 3+ wks (info only, does not override signal)"
    elif alarm_now:
        credit_detail = f"{base_credit_detail} — elevated (info only, does not override signal)"
    else:
        credit_detail = f"{base_credit_detail} — calm (info only)"

    raw_note = f" (raw weekly: {comp:.1f})" if pd.notna(comp) else ""

    pillars: List[Dict[str, Any]] = []
    for col, short_label, label in (
        ("smb_score", "Money & Bank Credit", "Broad Money & Bank Credit (45%)"),
        ("capacity_score", "Collateral & Lev", "Collateral & Leverage (30%)"),
        ("plumbing_score", "Conditions Mom", "Conditions Momentum (25%)"),
    ):
        pv = latest.get(col)
        if pd.notna(pv):
            pillars.append({"short_label": short_label, "label": label, "score": round(float(pv), 1)})

    if is_buy_now:
        signal_title = "BUY RISK ASSETS"
        signal_action = "Invest weekly new cash into Risk Assets (and deploy any parked T-Bill cash)"
        watch_tail = (
            f" Note: Credit Watch is elevated ({base_credit_detail}) as context only."
            if alarm_now
            else ""
        )
        plain_reason = (
            f"The {SIGNAL_EMA_WEEKS}-week Broad Liquidity trend is healthy ({smooth_now:.1f}/100{raw_note}). "
            f"Green for {streak_weeks} week{'s' if streak_weeks != 1 else ''}.{watch_tail}"
        )
        cushion = (smooth_now - SIGNAL_PAUSE_THRESHOLD) if pd.notna(smooth_now) else np.nan
        flip_conditions = [
            {
                "met": bool(pd.notna(smooth_now) and smooth_now >= SIGNAL_PAUSE_THRESHOLD),
                "label": f"{SIGNAL_EMA_WEEKS}-Week Broad Liquidity Trend stays ≥ {int(SIGNAL_PAUSE_THRESHOLD)}",
                "detail": (
                    f"Currently {smooth_now:.1f}/100 (+{cushion:.1f} pts above pause line){raw_note}"
                    if pd.notna(smooth_now)
                    else "N/A"
                ),
            },
            {
                "met": not alarm_now,
                "label": "Credit Watch (info only)",
                "detail": credit_detail,
            },
        ]
    else:
        signal_title = "DON'T BUY RISK — PARK CASH"
        signal_action = "Keep what you own; park weekly new cash in Non-Risk (T-Bills / Cash) until Green"
        plain_reason = (
            f"Keep existing holdings untouched and build dry powder in T-Bills/cash until the light flips Green. "
            f"Red because the {SIGNAL_EMA_WEEKS}-week Broad Liquidity trend is weak ({smooth_now:.1f}/100{raw_note}, needs ≥ {int(SIGNAL_BUY_THRESHOLD)})."
        )
        gap = max(0.0, SIGNAL_BUY_THRESHOLD - smooth_now) if pd.notna(smooth_now) else np.nan
        liq_ok = bool(pd.notna(smooth_now) and smooth_now >= SIGNAL_BUY_THRESHOLD)
        liq_detail = (
            f"Currently {smooth_now:.1f}/100 — needs +{gap:.1f} pts{raw_note}"
            if pd.notna(smooth_now)
            else "N/A"
        )
        flip_conditions = [
            {
                "met": liq_ok,
                "label": f"{SIGNAL_EMA_WEEKS}-Week Broad Liquidity Trend ≥ {int(SIGNAL_BUY_THRESHOLD)}",
                "detail": liq_detail,
            },
            {
                "met": not alarm_now,
                "label": "Credit Watch (info only)",
                "detail": credit_detail,
            },
        ]

    # Market alignment & buy-only stats
    px_daily = prices_df[ASSET_TICKERS].sort_index().ffill()
    valid_px_dates = prices_df[ASSET_TICKERS].dropna(how="all").index
    market_as_of_date = valid_px_dates.max() if len(valid_px_dates) > 0 else dates[-1]
    macro_lag_days = max(0, int((market_as_of_date - dates[-1]).days))
    macro_is_stale = macro_lag_days > WALCL_WARN_STALE_DAYS

    fri = px_daily.reindex(dates + pd.Timedelta(days=EXECUTION_LAG_DAYS), method="ffill")
    fri.index = dates
    valid_mask = fri[["SPY", "BTC-USD", "SHY"]].notna().all(axis=1)
    fri_v = fri.loc[valid_mask]
    buy_v = is_buy_series.loc[valid_mask]

    flips = int((is_buy_series != is_buy_series.shift(1)).sum() - 1) if len(is_buy_series) > 1 else 0
    whipsaw_count = 0
    if len(is_buy_series) > 1:
        run_len = 1
        for i in range(1, len(is_buy_series)):
            if bool(is_buy_series.iloc[i]) == bool(is_buy_series.iloc[i - 1]):
                run_len += 1
            else:
                if run_len <= 3:
                    whipsaw_count += 1
                run_len = 1

    pct_green = round(float(is_buy_series.mean() * 100.0), 1)
    pct_red = round(100.0 - pct_green, 1)

    spy_f13 = fri_v["SPY"].pct_change(13).shift(-13) * 100.0
    btc_f13 = fri_v["BTC-USD"].pct_change(13).shift(-13) * 100.0

    def _safe_mean(s: pd.Series) -> Optional[float]:
        v = s.dropna()
        return round(float(v.mean()), 1) if not v.empty else None

    fri_5y = fri_v.iloc[-260:] if len(fri_v) > 260 else fri_v
    buy_5y = buy_v.reindex(fri_5y.index)

    buy_only_dca = {
        "spy_signal": _simulate_buy_only_dca(fri_v["SPY"], fri_v["SHY"], buy_v),
        "spy_blind": _simulate_buy_only_dca(fri_v["SPY"], fri_v["SHY"], pd.Series(True, index=fri_v.index)),
        "btc_signal": _simulate_buy_only_dca(fri_v["BTC-USD"], fri_v["SHY"], buy_v),
        "btc_blind": _simulate_buy_only_dca(fri_v["BTC-USD"], fri_v["SHY"], pd.Series(True, index=fri_v.index)),
        "start_date": fri_v.index[0].strftime("%Y-%m-%d") if not fri_v.empty else "",
        "end_date": fri_v.index[-1].strftime("%Y-%m-%d") if not fri_v.empty else "",
        "weeks": int(len(fri_v)),
        "recent_5y": {
            "spy_signal": _simulate_buy_only_dca(fri_5y["SPY"], fri_5y["SHY"], buy_5y),
            "spy_blind": _simulate_buy_only_dca(fri_5y["SPY"], fri_5y["SHY"], pd.Series(True, index=fri_5y.index)),
            "btc_signal": _simulate_buy_only_dca(fri_5y["BTC-USD"], fri_5y["SHY"], buy_5y),
            "btc_blind": _simulate_buy_only_dca(fri_5y["BTC-USD"], fri_5y["SHY"], pd.Series(True, index=fri_5y.index)),
            "start_date": fri_5y.index[0].strftime("%Y-%m-%d") if not fri_5y.empty else "",
            "end_date": fri_5y.index[-1].strftime("%Y-%m-%d") if not fri_5y.empty else "",
            "weeks": int(len(fri_5y)),
        },
    }

    return {
        "is_buy_series": is_buy_series,
        "smooth_score_series": smooth_s,
        "smooth_score_now": None if pd.isna(smooth_now) else round(smooth_now, 1),
        "is_buy_now": is_buy_now,
        "signal_title": signal_title,
        "signal_action": signal_action,
        "plain_reason": plain_reason,
        "streak_weeks": int(streak_weeks),
        "streak_start_date": streak_start_date,
        "composite_now": None if pd.isna(comp) else round(comp, 1),
        "regime_now": regime_now,
        "credit_alarm_now": alarm_now,
        "sustained_credit_alarm_now": sustained_alarm_now,
        "credit_watch": credit_watch,
        "pillars": pillars,
        "flip_conditions": flip_conditions,
        "macro_as_of_date": dates[-1].strftime("%Y-%m-%d"),
        "market_as_of_date": market_as_of_date.strftime("%Y-%m-%d"),
        "macro_lag_days": macro_lag_days,
        "macro_is_stale": macro_is_stale,
        "is_provisional": is_provisional,
        "provisional_weeks": provisional_weeks,
        "live_spy_price": round(float(px_daily.loc[market_as_of_date, "SPY"]), 2) if pd.notna(px_daily.loc[market_as_of_date, "SPY"]) else None,
        "live_btc_price": round(float(px_daily.loc[market_as_of_date, "BTC-USD"]), 2) if pd.notna(px_daily.loc[market_as_of_date, "BTC-USD"]) else None,
        "stats": {
            "pct_green": pct_green,
            "pct_red": pct_red,
            "flip_count": flips,
            "whipsaw_count": whipsaw_count,
            "fwd_13w": {
                "spy_green": _safe_mean(spy_f13[buy_v]),
                "spy_red": _safe_mean(spy_f13[~buy_v]),
                "btc_green": _safe_mean(btc_f13[buy_v]),
                "btc_red": _safe_mean(btc_f13[~buy_v]),
            },
            "buy_only_dca": buy_only_dca,
        },
    }


def build_visual_signal_figure(
    liq_df: pd.DataFrame,
    prices_df: pd.DataFrame,
    binary_signal: Dict[str, Any],
) -> go.Figure:
    """Create the 2-panel visual signal chart: Risk Price w/ Green/Red zones + 6W Smoothed Liquidity."""
    dates = liq_df.index.sort_values()
    is_buy: pd.Series = binary_signal["is_buy_series"].reindex(dates).fillna(False).astype(bool)
    smooth_s: pd.Series = binary_signal.get(
        "smooth_score_series",
        liq_df.loc[dates, "composite"].astype(float).ewm(span=SIGNAL_EMA_WEEKS, adjust=False).mean(),
    ).reindex(dates)
    px_daily = prices_df[ASSET_TICKERS].sort_index().ffill()
    valid_px_dates = prices_df[ASSET_TICKERS].dropna(how="all").index
    market_end = valid_px_dates.max() if len(valid_px_dates) > 0 else dates[-1]

    # Build continuous weekly-plus-live price series so the line ends on the latest market close
    px_sig = px_daily.reindex(dates, method="ffill")
    if market_end > dates[-1]:
        live_row = pd.DataFrame([px_daily.loc[market_end].values], index=pd.DatetimeIndex([market_end]), columns=ASSET_TICKERS)
        px_plot = pd.concat([px_sig, live_row])
    else:
        px_plot = px_sig

    flip_to_buy_idx = is_buy.index[(is_buy) & (~is_buy.shift(1, fill_value=is_buy.iloc[0]))]
    flip_to_red_idx = is_buy.index[(~is_buy) & (is_buy.shift(1, fill_value=is_buy.iloc[0]))]

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        row_heights=[0.70, 0.30],
        subplot_titles=(
            "Green = BUY RISK (new cash into Stocks/Crypto)  ·  Red = DON'T BUY (park new cash in T-Bills)",
            f"6-Week Broad Liquidity Trend (0–100) — Buy ≥ {int(SIGNAL_BUY_THRESHOLD)} · Pause < {int(SIGNAL_PAUSE_THRESHOLD)}",
        ),
    )

    # Background Green / Red signal zones on BOTH panels
    for start_dt, end_dt, buy_flag in _binary_spans(is_buy, end_extend=market_end):
        fill = "rgba(16, 185, 129, 0.14)" if buy_flag else "rgba(239, 68, 68, 0.15)"
        for r in (1, 2):
            fig.add_vrect(
                x0=start_dt,
                x1=end_dt,
                fillcolor=fill,
                line_width=0,
                layer="below",
                row=r,
                col=1,
            )

    # Panel 1 traces: 0-2 = SPY (visible default), 3-5 = BTC (hidden default)
    fig.add_trace(
        go.Scatter(
            x=px_plot.index,
            y=px_plot["SPY"],
            mode="lines",
            name="Stocks (SPY)",
            visible=True,
            line=dict(color="#f8fafc", width=2.4),
            hovertemplate="%{x|%Y-%m-%d}<br>SPY: $%{y:,.2f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=flip_to_buy_idx,
            y=px_sig.loc[flip_to_buy_idx, "SPY"],
            mode="markers",
            name="Turned BUY ▲",
            visible=True,
            marker=dict(symbol="triangle-up", size=11, color="#10b981", line=dict(color="#022c22", width=1)),
            hovertemplate="%{x|%Y-%m-%d}<br><b>TURNED GREEN (BUY)</b><br>SPY: $%{y:,.2f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=flip_to_red_idx,
            y=px_sig.loc[flip_to_red_idx, "SPY"],
            mode="markers",
            name="Turned DON'T BUY ▼",
            visible=True,
            marker=dict(symbol="triangle-down", size=11, color="#ef4444", line=dict(color="#450a0a", width=1)),
            hovertemplate="%{x|%Y-%m-%d}<br><b>TURNED RED (PARK CASH)</b><br>SPY: $%{y:,.2f}<extra></extra>",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=px_plot.index,
            y=px_plot["BTC-USD"],
            mode="lines",
            name="Crypto (BTC)",
            visible=False,
            line=dict(color="#fbbf24", width=2.4),
            hovertemplate="%{x|%Y-%m-%d}<br>BTC: $%{y:,.0f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=flip_to_buy_idx,
            y=px_sig.loc[flip_to_buy_idx, "BTC-USD"],
            mode="markers",
            name="Turned BUY ▲",
            visible=False,
            marker=dict(symbol="triangle-up", size=11, color="#10b981", line=dict(color="#022c22", width=1)),
            hovertemplate="%{x|%Y-%m-%d}<br><b>TURNED GREEN (BUY)</b><br>BTC: $%{y:,.0f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=flip_to_red_idx,
            y=px_sig.loc[flip_to_red_idx, "BTC-USD"],
            mode="markers",
            name="Turned DON'T BUY ▼",
            visible=False,
            marker=dict(symbol="triangle-down", size=11, color="#ef4444", line=dict(color="#450a0a", width=1)),
            hovertemplate="%{x|%Y-%m-%d}<br><b>TURNED RED (PARK CASH)</b><br>BTC: $%{y:,.0f}<extra></extra>",
        ),
        row=1,
        col=1,
    )

    # Panel 2: faint raw weekly score + bold 6W smoothed trend (solid finalized + dashed BOJ lag)
    fig.add_hline(y=SIGNAL_BUY_THRESHOLD, line_width=1.3, line_dash="dash", line_color="#10b981", row=2, col=1)
    fig.add_hline(y=SIGNAL_PAUSE_THRESHOLD, line_width=1.2, line_dash="dot", line_color="#ef4444", row=2, col=1)

    fig.add_trace(
        go.Scatter(
            x=dates,
            y=liq_df.loc[dates, "composite"],
            mode="lines",
            name="Raw weekly",
            showlegend=False,
            line=dict(color="rgba(148, 163, 184, 0.30)", width=1.1),
            hovertemplate="%{x|%Y-%m-%d}<br>Raw weekly: %{y:.1f}<extra></extra>",
        ),
        row=2,
        col=1,
    )

    if "is_provisional" in liq_df.columns:
        final_mask = ~liq_df.loc[dates, "is_provisional"].astype(bool)
    else:
        final_mask = pd.Series(True, index=dates)
    final_s = smooth_s.loc[final_mask]
    prov_s = smooth_s.loc[~final_mask]

    fig.add_trace(
        go.Scatter(
            x=final_s.index,
            y=final_s.values,
            mode="lines",
            name="6W Liquidity Trend",
            line=dict(color="#38bdf8", width=2.6),
            hovertemplate="%{x|%Y-%m-%d}<br>6W Trend: %{y:.1f} / 100<extra></extra>",
        ),
        row=2,
        col=1,
    )

    if not prov_s.empty:
        prov_plot = pd.concat([final_s.iloc[[-1]], prov_s]) if not final_s.empty else prov_s
        fig.add_trace(
            go.Scatter(
                x=prov_plot.index,
                y=prov_plot.values,
                mode="lines+markers",
                name="Provisional (BOJ lag)",
                line=dict(color="#7dd3fc", width=2.3, dash="dash"),
                marker=dict(size=4.5, color="#7dd3fc"),
                hovertemplate="%{x|%Y-%m-%d}<br>6W Trend (BOJ lag): %{y:.1f} / 100<extra></extra>",
            ),
            row=2,
            col=1,
        )

    latest_smooth = float(smooth_s.iloc[-1])
    badge_col = "#10b981" if binary_signal["is_buy_now"] else "#ef4444"
    fig.add_annotation(
        x=dates[-1],
        y=latest_smooth,
        text=f"<b>{latest_smooth:.1f}</b>",
        showarrow=True,
        arrowhead=0,
        ax=28,
        ay=-14,
        font=dict(size=11, color="#f8fafc"),
        bgcolor="rgba(15, 23, 42, 0.90)",
        bordercolor=badge_col,
        borderwidth=1.4,
        borderpad=3,
        row=2,
        col=1,
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0f172a",
        plot_bgcolor="#0b1220",
        height=650,
        margin=dict(l=58, r=36, t=68, b=38),
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.03,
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
        gridcolor="rgba(148, 163, 184, 0.10)",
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
            x=1.0,
            xanchor="right",
            y=1.10,
            yanchor="top",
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
    fig.update_yaxes(gridcolor="rgba(148, 163, 184, 0.10)", zeroline=False)
    fig.update_yaxes(title_text="SPY ($)", type="linear", row=1, col=1)
    fig.update_yaxes(range=[0, 100], dtick=25, title_text="Score", row=2, col=1)

    for ann in fig.layout.annotations:
        if ann.text and not ann.text.startswith("<b>"):
            ann.font.size = 12
            ann.font.color = "#cbd5e1"

    return fig
