"""V3 Drawdown-First Capital Allocation & Point-in-Time Backtest Engine.

Pairs the Howell Balance-Sheet Capacity Regime signal from `liquidity_engine.py` with:
  - Weekly Guppy Multiple Moving Average Ribbon (GMMA: 6 short + 6 long EMAs)
  - Multi-horizon Rate of Change / Momentum (13W & 26W ROC)
  - 3M Liquidity Inflection Rescue (upgrades Stress -> Neutral when 3M ROC >= 70 pct)
  - Top-2 Relative Momentum Leader Rotation (recycles 50% of broken-asset cash
    into full-bull leaders during Expansion/Neutral when Credit Alarm is inactive)

Portfolio universe:
  - SPY     : Equities (Core Growth)
  - BTC-USD : Crypto (High-Beta Liquidity)
  - GLD     : Gold (Monetary Hedge)
  - DBC     : Commodities (Inflation / Real Assets)
  - SHY     : Cash / T-Bills (Dry Powder)

Execution discipline:
  - Macro & technical signals are observed on H.4.1 Wednesdays (released Thu 4:30pm ET).
  - Backtest execution uses Friday closes (Wednesday + 2 calendar days, ffilled)
    with zero look-ahead bias and 10 bps one-way trading friction per rebalance.
  - Tax-agnostic active rebalancing uses a 10% L1/2 portfolio drift tolerance.
  - Zero extra pip dependencies beyond pandas, numpy, requests, plotly.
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
    "SPY": {"label": "Equities", "role": "Core Growth"},
    "BTC-USD": {"label": "Crypto", "role": "High-Beta Liquidity"},
    "GLD": {"label": "Gold", "role": "Monetary Hedge"},
    "DBC": {"label": "Commodities", "role": "Inflation / Real Assets"},
    "SHY": {"label": "Cash / T-Bills", "role": "Dry Powder"},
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

YAHOO_CHART_HOSTS: Tuple[str, ...] = (
    "https://query1.finance.yahoo.com/v8/finance/chart",
    "https://query2.finance.yahoo.com/v8/finance/chart",
)
MARKET_START_DATE = "2015-01-01"
REQUEST_TIMEOUT_SEC = 20
MAX_RETRIES_PER_HOST = 2

# Weekly Guppy Multiple Moving Average (GMMA) & ROC Momentum parameters
GMMA_SHORT_SPANS: Tuple[int, ...] = (3, 5, 8, 10, 12, 15)
GMMA_LONG_SPANS: Tuple[int, ...] = (30, 35, 40, 45, 50, 60)
GMMA_ALL_SPANS: Tuple[int, ...] = GMMA_SHORT_SPANS + GMMA_LONG_SPANS
ROC_SHORT_WEEKS = 13
ROC_LONG_WEEKS = 26
VOL_LOOKBACK_WEEKS = 26

INFLECTION_RESCUE_THRESHOLD = 70.0
LEADER_MULT_THRESHOLD = 0.85
LEADER_REDEPLOY_FRAC = 0.50
LEADER_CAP_ADD = 0.15
LEADER_TOP_N = 2

TREND_SMA_WEEKS = 40  # Retained strictly for 40W warmup alignment & V2 benchmark
EXECUTION_LAG_DAYS = 2  # Wednesday H.4.1 -> Thursday release -> Friday close trade
STATIC_REBAL_TOL = 0.10
DYNAMIC_REBAL_TOL = 0.10  # Tax-agnostic active rebalance drift band
V2_SMA40_REBAL_TOL = 0.15
TRADING_COST_BPS = 10.0  # One-way friction per unit of turnover (round-trip = 2x drift)
WEEKLY_DCA_AMOUNT = 1000.0
CAUTION_TRIM_MAX = 0.10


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
) -> Tuple[pd.DataFrame, str]:
    """Fetch daily adjusted closes for the allocation universe with CSV cache fallback.

    Returns (prices_df, data_source_note). Raises RuntimeError only if live fetch fails
    AND no usable cached CSV exists.
    """
    ticker_list = list(tickers) if tickers is not None else list(ASSET_TICKERS)
    start_dt = datetime.fromisoformat(start_date).replace(tzinfo=timezone.utc)
    end_dt = datetime.now(timezone.utc)
    period1 = int(start_dt.timestamp())
    period2 = int(end_dt.timestamp()) + 86400

    cached_df = _load_cached_prices(cache_path)
    fetched: Dict[str, pd.Series] = {}
    failed: List[str] = []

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
                        fetched[ticker] = s
    finally:
        if own_session:
            sess.close()

    missing_completely = [t for t in ticker_list if t not in fetched or fetched[t].empty]
    if missing_completely:
        raise RuntimeError(
            f"Market price data unavailable for {missing_completely} and no cached CSV found at '{cache_path}'."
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
) -> Tuple[pd.Series, str]:
    """Fetch daily ICE BofA MOVE Index (^MOVE) from Yahoo Finance with CSV cache fallback.

    Returns (move_series, note). Never raises on outage; returns an empty Series if
    both live fetch and cache are unavailable so callers can fall back to DGS10 vol.
    """
    start_dt = datetime.fromisoformat(start_date).replace(tzinfo=timezone.utc)
    end_dt = datetime.now(timezone.utc)
    period1 = int(start_dt.timestamp())
    period2 = int(end_dt.timestamp()) + 86400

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
                last_date = cached_s.index.max().strftime("%Y-%m-%d")
                return cached_s, f"Cached ^MOVE ({last_date})"
        return pd.Series(dtype="float64", name="move"), "Fallback: DGS10 20D realized vol"
    finally:
        if own_session:
            sess.close()


def compute_caution_weights(
    weights: Dict[str, float],
    credit_alarm: bool,
    regime: str,
) -> Dict[str, float]:
    """Compute extra-caution weights when credit alarm is active.

    Trims up to 10% total proportionally from SPY + BTC-USD (capped at available weight)
    and splits the trimmed amount +50% SHY / +50% GLD.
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

    out[CASH_TICKER] += trim_total * 0.5
    out["GLD"] += trim_total * 0.5

    total = sum(out.values())
    if total > 0:
        out = {t: v / total for t, v in out.items()}
    return out


def _normalize_weights(w: Dict[str, float]) -> Dict[str, float]:
    total = sum(w.values())
    if total > 0.0:
        return {t: v / total for t, v in w.items()}
    return {t: (1.0 if t == CASH_TICKER else 0.0) for t in ASSET_TICKERS}


def compute_allocation_data(
    liq_df: pd.DataFrame,
    prices_df: pd.DataFrame,
    trend_sma_weeks: int = TREND_SMA_WEEKS,
    execution_lag_days: int = EXECUTION_LAG_DAYS,
) -> Dict[str, Any]:
    """Align prices to WALCL Wednesdays and compute V3 GMMA + ROC + Leader Rotation weights."""
    missing = [t for t in ASSET_TICKERS if t not in prices_df.columns]
    if missing:
        raise ValueError(f"prices_df missing required tickers: {missing}")

    dates = liq_df.index.sort_values()
    px_daily = prices_df[ASSET_TICKERS].sort_index().ffill()

    # Signal prices: Wednesday closes on WALCL dates (zero look-ahead)
    px_sig = px_daily.reindex(dates, method="ffill")

    # Execution prices: Friday close (Wednesday + 2 calendar days, ffilled)
    exec_dates = dates + pd.Timedelta(days=execution_lag_days)
    px_exec = px_daily.reindex(exec_dates, method="ffill")
    px_exec.index = dates

    # Retained 40W SMA for identical backtest start warmup & prior V2 benchmark
    sma40 = px_sig.rolling(window=trend_sma_weeks, min_periods=trend_sma_weeks).mean()
    pct_vs_sma40 = ((px_sig / sma40) - 1.0) * 100.0
    below_sma = sma40.notna() & (px_sig <= sma40)
    downtrend_2wk = (below_sma & below_sma.shift(1, fill_value=False)).fillna(False)

    # Weekly Guppy Multiple Moving Average Ribbon (GMMA): 6 short + 6 long EMAs
    emas = [px_sig.ewm(span=span, adjust=False).mean() for span in GMMA_ALL_SPANS]
    n_short = len(GMMA_SHORT_SPANS)
    gmma_short = sum(emas[:n_short]) / float(n_short)
    gmma_long = sum(emas[n_short:]) / float(len(GMMA_LONG_SPANS))
    gmma_spread_pct = ((gmma_short / gmma_long.replace(0.0, np.nan)) - 1.0) * 100.0
    gmma_order = sum((emas[i] > emas[i + 1]).astype(float) for i in range(len(emas) - 1)) / float(len(emas) - 1)

    # Multi-horizon Rate of Change / Momentum & Volatility-Adjusted Momentum
    roc_13w_pct = px_sig.pct_change(ROC_SHORT_WEEKS) * 100.0
    roc_26w_pct = px_sig.pct_change(ROC_LONG_WEEKS) * 100.0
    vol_26w = px_sig.pct_change().rolling(VOL_LOOKBACK_WEEKS, min_periods=ROC_SHORT_WEEKS).std() * np.sqrt(52.0)
    risk_adj_mom = (0.5 * (roc_13w_pct / 100.0) + 0.5 * (roc_26w_pct / 100.0)) / vol_26w.replace(0.0, np.nan)

    target_rows: List[Dict[str, float]] = []
    caution_rows: List[Dict[str, float]] = []
    mult_rows: List[Dict[str, float]] = []
    boost_rows: List[Dict[str, float]] = []
    eff_regimes: List[str] = []
    rescued_flags: List[bool] = []

    has_regime = "regime" in liq_df.columns
    has_inflection = "inflection_score" in liq_df.columns
    has_alarm = "credit_alarm" in liq_df.columns

    for dt in dates:
        regime = str(liq_df.loc[dt, "regime"]) if has_regime and pd.notna(liq_df.loc[dt, "regime"]) else "Neutral / Chop"
        inf_val = liq_df.loc[dt, "inflection_score"] if has_inflection else np.nan
        credit_alarm = bool(liq_df.loc[dt, "credit_alarm"]) if has_alarm and pd.notna(liq_df.loc[dt, "credit_alarm"]) else False

        # 3M Liquidity Inflection Rescue: upgrade Stress -> Neutral when 3M ROC surges
        inflection_rescued = (
            regime == "Stress / Risk-Off"
            and pd.notna(inf_val)
            and float(inf_val) >= INFLECTION_RESCUE_THRESHOLD
        )
        effective_regime = "Neutral / Chop" if inflection_rescued else regime
        eff_regimes.append(effective_regime)
        rescued_flags.append(bool(inflection_rescued))

        base = dict(REGIME_BASE_WEIGHTS.get(effective_regime, BASE_STRATEGIC_WEIGHTS))
        w = dict(base)
        leaders: List[str] = []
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
            mult = 0.5 * go + 0.5 * ms
            row_mult[asset] = mult

            cut = w[asset] * (1.0 - mult)
            w[asset] -= cut
            w[CASH_TICKER] += cut

            if mult >= LEADER_MULT_THRESHOLD:
                leaders.append(asset)

        # Relative Momentum Leader Rotation: recycle half of freed cash into top-2 leaders
        # only during Expansion/Neutral when Credit Alarm is inactive.
        leader_boost: Dict[str, float] = {a: 0.0 for a in RISKY_TICKERS}
        if leaders and effective_regime != "Stress / Risk-Off" and not credit_alarm:
            scores: Dict[str, float] = {}
            for a in leaders:
                ram = risk_adj_mom.loc[dt, a]
                if pd.notna(ram) and float(ram) > 0.0:
                    scores[a] = float(ram)
            if scores:
                top = sorted(scores, key=scores.get, reverse=True)[:LEADER_TOP_N]
                extra_cash = max(0.0, w[CASH_TICKER] - base[CASH_TICKER])
                redeploy = extra_cash * LEADER_REDEPLOY_FRAC
                if redeploy > 0.0:
                    for a in top:
                        add = min(redeploy / float(len(top)), LEADER_CAP_ADD)
                        w[a] += add
                        w[CASH_TICKER] -= add
                        leader_boost[a] = add

        w_norm = _normalize_weights(w)
        mult_rows.append(row_mult)
        boost_rows.append(leader_boost)
        target_rows.append(w_norm)
        caution_rows.append(compute_caution_weights(w_norm, credit_alarm, effective_regime))

    target_weights = pd.DataFrame(target_rows, index=dates, columns=ASSET_TICKERS, dtype="float64")
    caution_weights = pd.DataFrame(caution_rows, index=dates, columns=ASSET_TICKERS, dtype="float64")
    trend_mult = pd.DataFrame(mult_rows, index=dates, columns=RISKY_TICKERS, dtype="float64")
    leader_boosts = pd.DataFrame(boost_rows, index=dates, columns=RISKY_TICKERS, dtype="float64")
    effective_regimes_s = pd.Series(eff_regimes, index=dates, name="effective_regime")
    inflection_rescued_s = pd.Series(rescued_flags, index=dates, dtype=bool, name="inflection_rescued")

    return {
        "px_sig": px_sig,
        "px_exec": px_exec,
        "sma40": sma40,
        "pct_vs_sma40": pct_vs_sma40,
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
        "leader_boosts": leader_boosts,
        "effective_regimes": effective_regimes_s,
        "inflection_rescued": inflection_rescued_s,
        "target_weights": target_weights,
        "caution_weights": caution_weights,
    }


def _simulate_lump_sum_portfolio(
    returns_df: pd.DataFrame,
    target_weights_df: pd.DataFrame,
    rebal_tol: float,
    cost_bps: float = TRADING_COST_BPS,
) -> Dict[str, Any]:
    """Simulate a drift-band rebalanced portfolio indexed to 100, net of trading costs."""
    idx = returns_df.index
    cols = ASSET_TICKERS
    val = 100.0
    cur_w = target_weights_df.iloc[0][cols].values.astype(float)
    equity = [val]
    turnover = 0.0
    rebal_events = 0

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
        if drift >= rebal_tol:
            val *= 1.0 - drift * (cost_bps / 10000.0) * 2.0
            turnover += drift
            rebal_events += 1
            cur_w = tgt.copy()
        equity.append(val)

    eq_s = pd.Series(equity, index=idx, dtype="float64")
    dd_s = (eq_s / eq_s.cummax() - 1.0) * 100.0
    years = max((idx[-1] - idx[0]).days / 365.25, 1e-6)
    cagr_pct = ((eq_s.iloc[-1] / eq_s.iloc[0]) ** (1.0 / years) - 1.0) * 100.0
    max_dd_pct = float(dd_s.min())

    weekly_rets = eq_s.pct_change().dropna()
    ret_std = float(weekly_rets.std())
    sharpe = float((weekly_rets.mean() / ret_std) * np.sqrt(52.0)) if ret_std > 0.0 else 0.0
    downside = weekly_rets[weekly_rets < 0.0]
    down_std = float(downside.std()) if len(downside) >= 2 else 0.0
    sortino = float((weekly_rets.mean() / down_std) * np.sqrt(52.0)) if down_std > 0.0 and np.isfinite(down_std) else 0.0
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
    """Buy fixed strategic weights every week; never sell."""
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
    rebal_tol: float = DYNAMIC_REBAL_TOL,
    cost_bps: float = TRADING_COST_BPS,
) -> Dict[str, Any]:
    """Weekly new-cash routing with tax-agnostic full rebalance when drift >= rebal_tol."""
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

        if drift >= rebal_tol:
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
    """Build benchmark weight series for Prior V2 (40W SMA) and Pure Price (GMMA+ROC)."""
    downtrend_2wk: pd.DataFrame = alloc_data["downtrend_2wk"]
    trend_mult: pd.DataFrame = alloc_data["trend_mult"]

    v2_rows: List[Dict[str, float]] = []
    pure_rows: List[Dict[str, float]] = []

    for dt in valid_idx:
        regime = str(liq_df.loc[dt, "regime"]) if "regime" in liq_df.columns else "Neutral / Chop"

        # Prior V2: Liquidity base + 40W SMA 2W downtrend halving into SHY
        w_v2 = dict(REGIME_BASE_WEIGHTS.get(regime, BASE_STRATEGIC_WEIGHTS))
        for a in RISKY_TICKERS:
            if bool(downtrend_2wk.loc[dt, a]):
                cut = w_v2[a] * 0.5
                w_v2[a] -= cut
                w_v2[CASH_TICKER] += cut
        v2_rows.append(_normalize_weights(w_v2))

        # Pure Price: Strategic weights scaled by GMMA + ROC multiplier (NO liquidity)
        w_pure = dict(BASE_STRATEGIC_WEIGHTS)
        for a in RISKY_TICKERS:
            mult = float(trend_mult.loc[dt, a])
            cut = w_pure[a] * (1.0 - mult)
            w_pure[a] -= cut
            w_pure[CASH_TICKER] += cut
        pure_rows.append(_normalize_weights(w_pure))

    return (
        pd.DataFrame(v2_rows, index=valid_idx, columns=ASSET_TICKERS, dtype="float64"),
        pd.DataFrame(pure_rows, index=valid_idx, columns=ASSET_TICKERS, dtype="float64"),
    )


def _comparison_row(name: str, metrics: Dict[str, Any]) -> Dict[str, Any]:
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
    }


def run_point_in_time_backtest(
    liq_df: pd.DataFrame,
    alloc_data: Dict[str, Any],
) -> Dict[str, Any]:
    """Run strict point-in-time backtest (Wednesday signal -> Friday close, net 10 bps)."""
    px_exec: pd.DataFrame = alloc_data["px_exec"]
    sma40: pd.DataFrame = alloc_data["sma40"]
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
    w_dyn_sub = target_weights.loc[valid_idx, ASSET_TICKERS]
    w_static_sub = pd.DataFrame(
        [BASE_STRATEGIC_WEIGHTS] * len(valid_idx),
        index=valid_idx,
        columns=ASSET_TICKERS,
        dtype="float64",
    )
    w_v2_sub, w_pure_sub = _build_ablation_weights(liq_df, alloc_data, valid_idx)
    reg_sub = liq_df.loc[valid_idx, "regime"].astype(str)

    dynamic_bt = _simulate_lump_sum_portfolio(rets_sub, w_dyn_sub, rebal_tol=DYNAMIC_REBAL_TOL, cost_bps=TRADING_COST_BPS)
    static_bt = _simulate_lump_sum_portfolio(rets_sub, w_static_sub, rebal_tol=STATIC_REBAL_TOL, cost_bps=TRADING_COST_BPS)
    v2_bt = _simulate_lump_sum_portfolio(rets_sub, w_v2_sub, rebal_tol=V2_SMA40_REBAL_TOL, cost_bps=TRADING_COST_BPS)
    pure_bt = _simulate_lump_sum_portfolio(rets_sub, w_pure_sub, rebal_tol=DYNAMIC_REBAL_TOL, cost_bps=TRADING_COST_BPS)

    dca_static = _simulate_dca_static(px_sub, BASE_STRATEGIC_WEIGHTS, weekly_amount=WEEKLY_DCA_AMOUNT)
    dca_active = _simulate_dca_active_rebal(
        px_sub,
        w_dyn_sub,
        weekly_amount=WEEKLY_DCA_AMOUNT,
        rebal_tol=DYNAMIC_REBAL_TOL,
        cost_bps=TRADING_COST_BPS,
    )

    model_comparison: List[Dict[str, Any]] = [
        _comparison_row("V3: Liquidity + Guppy + ROC (Active)", dynamic_bt),
        _comparison_row("Prior V2: Liquidity + 40W SMA", v2_bt),
        _comparison_row("Pure Price: Guppy + ROC (No Liquidity)", pure_bt),
        _comparison_row("Static Strategic (45/15/15/10/15)", static_bt),
    ]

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
        "static": static_bt,
        "dynamic": dynamic_bt,
        "v2_sma40": v2_bt,
        "pure_gmma_roc": pure_bt,
        "dca_static": dca_static,
        "dca_active": dca_active,
        "model_comparison": model_comparison,
        "regime_matrix": regime_matrix,
        "regimes": reg_sub,
    }


def _classify_trend_label(mult: float) -> str:
    if mult >= 0.85:
        return "Full Bull"
    if mult >= 0.65:
        return "Bullish"
    if mult >= 0.40:
        return "Mixed / Turning"
    if mult >= 0.20:
        return "Weakening"
    return "Bearish"


def build_weekly_action_ticket(
    liq_df: pd.DataFrame,
    alloc_data: Dict[str, Any],
    data_source_note: str = "",
) -> Dict[str, Any]:
    """Build the plain-English weekly capital allocation ticket for the latest observation."""
    latest_dt = liq_df.index[-1]
    latest_liq = liq_df.iloc[-1]

    regime = str(latest_liq["regime"])
    effective_regime = str(alloc_data["effective_regimes"].loc[latest_dt])
    inflection_rescued = bool(alloc_data["inflection_rescued"].loc[latest_dt])
    regime_weeks = int(latest_liq["regime_weeks"]) if "regime_weeks" in liq_df.columns and pd.notna(latest_liq["regime_weeks"]) else 1
    regime_changed = bool(latest_liq["regime_changed"]) if "regime_changed" in liq_df.columns and pd.notna(latest_liq["regime_changed"]) else False
    credit_alarm = bool(latest_liq["credit_alarm"]) if "credit_alarm" in liq_df.columns and pd.notna(latest_liq["credit_alarm"]) else False

    alarm_reasons: List[str] = []
    ccc_val = latest_liq.get("ccc_oas_pct")
    if pd.notna(ccc_val) and float(ccc_val) >= 10.0:
        alarm_reasons.append(f"CCC junk OAS at {float(ccc_val):.2f}% (≥10% stress)")
    sofr_diff = latest_liq.get("sofr_effr_bps")
    if pd.notna(sofr_diff) and float(sofr_diff) >= 15.0:
        alarm_reasons.append(f"SOFR−EFFR at {float(sofr_diff):+.1f} bps (≥+15 bps stress)")

    px_sig: pd.DataFrame = alloc_data["px_sig"]
    gmma_order: pd.DataFrame = alloc_data["gmma_order"]
    gmma_spread_pct: pd.DataFrame = alloc_data["gmma_spread_pct"]
    roc_13w_pct: pd.DataFrame = alloc_data["roc_13w_pct"]
    roc_26w_pct: pd.DataFrame = alloc_data["roc_26w_pct"]
    trend_mult: pd.DataFrame = alloc_data["trend_mult"]
    leader_boosts: pd.DataFrame = alloc_data["leader_boosts"]
    target_weights: pd.DataFrame = alloc_data["target_weights"]
    caution_weights: pd.DataFrame = alloc_data["caution_weights"]

    cash_target = float(target_weights.loc[latest_dt, CASH_TICKER])
    weak_risk_assets = [
        t for t in CORE_RISK_TICKERS if float(trend_mult.loc[latest_dt, t]) < 0.50
    ]

    if (
        effective_regime == "Stress / Risk-Off"
        or (effective_regime == "Contraction (Headwind)" and credit_alarm)
        or cash_target >= 0.50
    ):
        action_status = "DEFENSIVE — REBALANCE TO TARGETS"
        action_level = "alert"
        action_headline = "DEFENSIVE — Rebalance to Target Weights & Protect Capital"
        why_bits = [f"{effective_regime} (Wk {regime_weeks})"]
        if credit_alarm:
            why_bits.append("active Credit Alarm")
        if weak_risk_assets:
            why_bits.append(f"weak Guppy/ROC in {', '.join(weak_risk_assets)}")
        else:
            why_bits.append(f"target Cash / T-Bills at {cash_target * 100.0:.1f}%")
        action_summary = (
            f"Macro and momentum signals favor defense ({'; '.join(why_bits)}). "
            f"Park new weekly cash in SHY / target weights and rebalance the portfolio directly to targets "
            f"if total portfolio drift is ≥ {int(DYNAMIC_REBAL_TOL * 100)}%."
        )
    elif inflection_rescued or (effective_regime == "Expansion (Risk-On)" and (regime_changed or regime_weeks <= 2)):
        action_status = "DEPLOY / RE-ENTER RISK"
        action_level = "deploy"
        if inflection_rescued:
            action_headline = "DEPLOY / RE-ENTER RISK — 3M Liquidity Inflection Rescue Active"
            action_summary = (
                f"3-month G3 liquidity surged (≥{int(INFLECTION_RESCUE_THRESHOLD)}th percentile), upgrading "
                "Stress / Risk-Off to Neutral / Chop early. Deploy SHY dry powder and new cash into bullish "
                "Guppy + ROC buckets as trends turn upward."
            )
        else:
            action_headline = "DEPLOY / RE-ENTER RISK — Expansion Confirmed"
            action_summary = (
                f"Liquidity confirmed Expansion / Risk-On (Week {regime_weeks}). "
                "Deploy excess Cash / T-Bills (SHY) alongside this week's new cash into bullish "
                "Guppy + ROC buckets."
            )
    else:
        action_status = "ROUTE NEW CASH / CHECK 10% DRIFT"
        action_level = "hold"
        action_headline = "ROUTE NEW CASH — Check 10% Portfolio Drift Band"
        if credit_alarm:
            action_summary = (
                f"Active regime: {effective_regime} (Week {regime_weeks}). Allocate this week's new cash "
                "using the split below and rebalance existing holdings only when drift ≥ 10%. "
                "The Credit Alarm extra-caution toggle is on by default to shift up to 10% from Equities/Crypto into Gold & T-Bills."
            )
        else:
            action_summary = (
                f"Active regime: {effective_regime} (Week {regime_weeks}). Allocate this week's new cash "
                "using the calculator below and rebalance existing holdings when total portfolio drift reaches 10%."
            )

    assets: List[Dict[str, Any]] = []
    for ticker in ASSET_TICKERS:
        cfg = ASSET_CONFIG[ticker]
        price = px_sig.loc[latest_dt, ticker]
        r13 = roc_13w_pct.loc[latest_dt, ticker]
        r26 = roc_26w_pct.loc[latest_dt, ticker]
        tgt_w = float(target_weights.loc[latest_dt, ticker])
        caut_w = float(caution_weights.loc[latest_dt, ticker])

        if ticker == CASH_TICKER:
            go_pct = None
            sp_pct = None
            mult_pct = None
            boost_pct = 0.0
            trend_label = "Dry Powder"
            if credit_alarm and caut_w > tgt_w + 1e-6:
                note = "Absorbs defensive cuts & credit-alarm buffer"
            elif tgt_w >= 0.40:
                note = "Primary ballast — protect capital in T-Bills"
            else:
                note = "Minimal cash reserve — stay deployed in leaders"
        else:
            go_val = gmma_order.loc[latest_dt, ticker]
            sp_val = gmma_spread_pct.loc[latest_dt, ticker]
            mult_val = float(trend_mult.loc[latest_dt, ticker])
            boost_val = float(leader_boosts.loc[latest_dt, ticker])
            go_pct = None if pd.isna(go_val) else float(go_val) * 100.0
            sp_pct = None if pd.isna(sp_val) else float(sp_val)
            mult_pct = mult_val * 100.0
            boost_pct = boost_val * 100.0
            trend_label = _classify_trend_label(mult_val)

            if trend_label in ("Full Bull", "Bullish"):
                note = "Strong Guppy ribbon + positive momentum"
            elif trend_label == "Mixed / Turning":
                note = "Partial trend alignment — scale cautiously"
            elif trend_label == "Weakening":
                note = "Momentum fading — trim toward SHY"
            else:
                note = "Broken ribbon & negative ROC — step aside into SHY"

            if boost_pct > 0.05:
                note += f" (+{boost_pct:.1f}% leader rotation)"

        assets.append(
            {
                "ticker": ticker,
                "label": cfg["label"],
                "role": cfg["role"],
                "price": None if pd.isna(price) else float(price),
                "gmma_order_pct": go_pct,
                "gmma_spread_pct": sp_pct,
                "roc_13w_pct": None if pd.isna(r13) else float(r13),
                "roc_26w_pct": None if pd.isna(r26) else float(r26),
                "ret_13w_pct": None if pd.isna(r13) else float(r13),
                "trend_mult_pct": mult_pct,
                "leader_boost_pct": boost_pct,
                "trend_label": trend_label,
                "target_weight": round(tgt_w, 4),
                "caution_weight": round(caut_w, 4),
                "action_note": note,
            }
        )

    return {
        "as_of_date": latest_dt.strftime("%Y-%m-%d"),
        "regime": regime,
        "effective_regime": effective_regime,
        "inflection_rescued": inflection_rescued,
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


def export_allocation_history(
    liq_df: pd.DataFrame,
    alloc_data: Dict[str, Any],
    backtest: Dict[str, Any],
    output_path: Path = ALLOCATION_HISTORY_PATH,
) -> None:
    """Export weekly V3 allocation signals, weights, and backtest equity curves to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    idx = liq_df.index
    out = pd.DataFrame(index=idx)
    out.index.name = "date"
    out["regime"] = liq_df["regime"]
    out["effective_regime"] = alloc_data["effective_regimes"]
    out["inflection_rescued"] = alloc_data["inflection_rescued"].astype(bool)
    if "credit_alarm" in liq_df.columns:
        out["credit_alarm"] = liq_df["credit_alarm"].astype(bool)

    for ticker in ASSET_TICKERS:
        safe = ticker.lower().replace("-", "_")
        out[f"{safe}_price"] = alloc_data["px_sig"][ticker].round(4)
        out[f"{safe}_gmma_order_pct"] = (alloc_data["gmma_order"][ticker] * 100.0).round(2)
        out[f"{safe}_gmma_spread_pct"] = alloc_data["gmma_spread_pct"][ticker].round(2)
        out[f"{safe}_roc_13w_pct"] = alloc_data["roc_13w_pct"][ticker].round(2)
        out[f"{safe}_roc_26w_pct"] = alloc_data["roc_26w_pct"][ticker].round(2)
        if ticker != CASH_TICKER:
            out[f"{safe}_trend_mult_pct"] = (alloc_data["trend_mult"][ticker] * 100.0).round(2)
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
    cost_bps = backtest.get("cost_bps", TRADING_COST_BPS)

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.09,
        row_heights=[0.65, 0.35],
        subplot_titles=(
            (
                f"Growth of $100 (Fri Close, net {cost_bps:.0f} bps): "
                f"V3 {dyn['cagr_pct']:.1f}% CAGR (Calmar {dyn['calmar']:.2f}) vs "
                f"Static {sta['cagr_pct']:.1f}% CAGR (Calmar {sta['calmar']:.2f})"
            ),
            (
                f"Underwater Drawdown (%): "
                f"V3 Max {dyn['max_dd_pct']:.1f}% vs Static Max {sta['max_dd_pct']:.1f}%"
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
            name=f"V3 Liquidity + Guppy + ROC (10% drift, net {cost_bps:.0f}bps)",
            line=dict(color="#38bdf8", width=2.4),
            hovertemplate="%{x|%Y-%m-%d}<br>V3: $%{y:.1f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=sta_eq.index,
            y=sta_eq,
            mode="lines",
            name=f"Static Benchmark (10% drift, net {cost_bps:.0f}bps)",
            line=dict(color="#94a3b8", width=1.9, dash="dash"),
            hovertemplate="%{x|%Y-%m-%d}<br>Static: $%{y:.1f}<extra></extra>",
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
            name="V3 Drawdown",
            fill="tozeroy",
            fillcolor="rgba(56, 189, 248, 0.16)",
            line=dict(color="#38bdf8", width=1.8),
            showlegend=False,
            hovertemplate="%{x|%Y-%m-%d}<br>V3 DD: %{y:.1f}%<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=sta_dd.index,
            y=sta_dd,
            mode="lines",
            name="Static Drawdown",
            line=dict(color="#f59e0b", width=1.6, dash="dot"),
            showlegend=False,
            hovertemplate="%{x|%Y-%m-%d}<br>Static DD: %{y:.1f}%<extra></extra>",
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
