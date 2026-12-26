"""Unit tests for the allocation engine, ticket and page calculator."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

import allocation_engine as ae
import liquidity_engine as le


def _make_synthetic_liq_and_prices(
    n_weeks: int = 90,
    credit_alarm: bool = True,
    is_provisional: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    wed_dates = pd.date_range("2024-01-03", periods=n_weeks, freq="W-WED")
    daily_dates = pd.date_range(
        wed_dates[0] - pd.Timedelta(days=10),
        wed_dates[-1] + pd.Timedelta(days=7),
        freq="D",
    )
    td = np.arange(len(daily_dates), dtype=float)

    prices = pd.DataFrame(
        {
            "SPY": 450.0 * (1.0005 ** td) * (1.0 + 0.03 * np.sin(td / 25.0)),
            "BTC-USD": 40000.0 * (1.0012 ** td) * (1.0 + 0.08 * np.sin(td / 18.0)),
            "GLD": 190.0 * (1.0004 ** td) * (1.0 + 0.02 * np.cos(td / 30.0)),
            "DBC": 22.0 * (1.0 + 0.04 * np.sin(td / 28.0)),
            "SHY": 81.0 * (1.0001 ** td),
        },
        index=daily_dates,
    )
    prices.index.name = "date"

    regimes = []
    for i in range(n_weeks):
        if i < 30:
            regimes.append("Expansion (Risk-On)")
        elif i < 55:
            regimes.append("Neutral / Chop")
        elif i < 75:
            regimes.append("Contraction (Headwind)")
        else:
            regimes.append("Stress / Risk-Off")

    liq = pd.DataFrame(
        {
            "fed_assets_bn": 7000.0,
            "tga_bn": 700.0,
            "rrp_bn": 200.0,
            "us_net_liq_bn": 6100.0,
            "ecb_usd_bn": 6500.0,
            "boj_usd_bn": 4200.0,
            "g3_liquidity_bn": 16800.0,
            "g3_6m_roc_pct": 2.0,
            "g3_3m_roc_pct": 1.0,
            "foreign_custody_bn": 2550.0,
            "mmf_shadow_bn": 3040.0,
            "shadow_monetary_base_bn": 22390.0,
            "bank_credit_bn": 20000.0,
            "broad_liquidity_bn": 42390.0,
            "broad_6m_roc_pct": 1.5,
            "broad_3m_roc_pct": 0.8,
            "smb_6m_roc_pct": 1.8,
            "smb_3m_roc_pct": 0.9,
            "move_index": 88.5,
            "move_13w_chg": 0.0,
            "collateral_mult": 1.0 / 1.885,
            "cm_6m_roc_pct": 2.4,
            "cm_3m_roc_pct": 1.1,
            "nfci_leverage": -0.02,
            "nfci_lev_26w_chg": -0.01,
            "baa10y_pct": 1.6,
            "baa_13w_chg": 0.0,
            "nfci": -0.4,
            "nfci_13w_chg": 0.0,
            "broad_usd": 118.0,
            "usd_6m_roc_pct": 0.5,
            "dgs10_vol_bps": 75.0,
            "ccc_oas_pct": 12.5 if credit_alarm else 7.5,
            "sofr_effr_bps": 2.0,
            "sofr_vol_bn": 3240.0,
            "qty_score": 40.0,
            "smb_score": 55.0,
            "capacity_score": 52.0,
            "plumbing_score": 50.0,
            "impulse_score": 55.0,
            "inflection_score": 52.0,
            "stress_score": 50.0,
            "composite": 52.75,
            "is_provisional": is_provisional,
            "raw_regime": regimes,
            "regime": regimes,
            "regime_weeks": 5,
            "regime_changed": False,
            "credit_alarm": credit_alarm,
        },
        index=wed_dates,
    )
    liq.index.name = "date"
    return liq, prices


class TestAllocationEngine(unittest.TestCase):
    def test_v2_40w_sma_halves_downtrend_and_holds_1wk_watch(self) -> None:
        liq, prices = _make_synthetic_liq_and_prices(n_weeks=90, credit_alarm=False)
        liq["regime"] = "Expansion (Risk-On)"
        td = np.arange(len(prices), dtype=float)
        # Steady uptrend for SPY/GLD/DBC, steady downtrend for BTC-USD
        prices["SPY"] = 400.0 * (1.001 ** td)
        prices["BTC-USD"] = 80000.0 * (0.9985 ** td)
        prices["GLD"] = 180.0 * (1.0005 ** td)
        prices["DBC"] = 20.0 * (1.0005 ** td)

        data = ae.compute_allocation_data(liq, prices)
        last = liq.index[-1]

        self.assertFalse(bool(data["downtrend_2wk"].loc[last, "SPY"]))
        self.assertTrue(bool(data["downtrend_2wk"].loc[last, "BTC-USD"]))
        self.assertAlmostEqual(data["target_weights"].loc[last, "SPY"], 0.50, places=4)
        self.assertAlmostEqual(data["target_weights"].loc[last, "BTC-USD"], 0.125, places=4)
        self.assertAlmostEqual(data["target_weights"].loc[last, "SHY"], 0.175, places=4)
        self.assertAlmostEqual(data["target_weights"].loc[last].sum(), 1.0, places=6)

        # Single week below 40W SMA on SPY must NOT cut weight yet
        prices_1wk = prices.copy()
        prices_1wk.loc[last, "SPY"] = 100.0
        data_1wk = ae.compute_allocation_data(liq, prices_1wk)
        self.assertFalse(bool(data_1wk["downtrend_2wk"].loc[last, "SPY"]))
        self.assertAlmostEqual(data_1wk["target_weights"].loc[last, "SPY"], 0.50, places=4)

    def test_caution_weights_route_100pct_shy_when_gld_downtrend(self) -> None:
        base = ae.REGIME_BASE_WEIGHTS["Neutral / Chop"]

        # GLD healthy -> 50% SHY / 50% GLD split
        caut_ok = ae.compute_caution_weights(base, credit_alarm=True, regime="Neutral / Chop", gld_downtrend=False)
        self.assertAlmostEqual(sum(caut_ok.values()), 1.0, places=6)
        self.assertAlmostEqual(caut_ok["SPY"] + caut_ok["BTC-USD"], base["SPY"] + base["BTC-USD"] - 0.10, places=6)
        self.assertAlmostEqual(caut_ok["SHY"], base["SHY"] + 0.05, places=6)
        self.assertAlmostEqual(caut_ok["GLD"], base["GLD"] + 0.05, places=6)

        # GLD in 2W downtrend -> 100% SHY, zero add to GLD
        caut_down = ae.compute_caution_weights(base, credit_alarm=True, regime="Neutral / Chop", gld_downtrend=True)
        self.assertAlmostEqual(sum(caut_down.values()), 1.0, places=6)
        self.assertAlmostEqual(caut_down["SHY"], base["SHY"] + 0.10, places=6)
        self.assertAlmostEqual(caut_down["GLD"], base["GLD"], places=6)

        stress_base = ae.REGIME_BASE_WEIGHTS["Stress / Risk-Off"]
        self.assertEqual(
            ae.compute_caution_weights(stress_base, credit_alarm=True, regime="Stress / Risk-Off", gld_downtrend=True),
            stress_base,
        )

        tiny = {"SPY": 0.04, "BTC-USD": 0.02, "GLD": 0.30, "DBC": 0.14, "SHY": 0.50}
        tiny_caut = ae.compute_caution_weights(tiny, credit_alarm=True, regime="Contraction (Headwind)", gld_downtrend=True)
        self.assertAlmostEqual(tiny_caut["SPY"] + tiny_caut["BTC-USD"], 0.0, places=6)
        self.assertAlmostEqual(tiny_caut["SHY"], 0.56, places=6)
        self.assertAlmostEqual(tiny_caut["GLD"], 0.30, places=6)

    def test_live_ticket_uses_latest_market_prices_over_stale_walcl(self) -> None:
        liq, prices = _make_synthetic_liq_and_prices(n_weeks=60, credit_alarm=True, is_provisional=True)
        liq["regime"] = "Contraction (Headwind)"
        # Extend market prices 10 days past the last WALCL date with a sharp SPY jump
        extra_dates = pd.date_range(liq.index[-1] + pd.Timedelta(days=1), periods=10, freq="D")
        extra_px = pd.DataFrame(index=extra_dates, columns=ae.ASSET_TICKERS, dtype="float64")
        for t in ae.ASSET_TICKERS:
            extra_px[t] = float(prices.loc[liq.index[-1], t])
        extra_px["SPY"] = 999.0
        prices_ext = pd.concat([prices.loc[: liq.index[-1]], extra_px])

        data = ae.compute_allocation_data(liq, prices_ext)
        ticket = ae.build_weekly_action_ticket(liq, data, data_source_note="Live Test")
        spy_row = next(a for a in ticket["assets"] if a["ticker"] == "SPY")

        self.assertEqual(ticket["macro_as_of_date"], liq.index[-1].strftime("%Y-%m-%d"))
        self.assertEqual(ticket["market_as_of_date"], extra_dates[-1].strftime("%Y-%m-%d"))
        self.assertEqual(ticket["macro_lag_days"], 10)
        self.assertTrue(ticket["macro_is_stale"])
        self.assertTrue(ticket["is_provisional"])
        self.assertAlmostEqual(spy_row["price"], 999.0, places=2)

    def test_point_in_time_execution_lag_uses_friday_close(self) -> None:
        liq, prices = _make_synthetic_liq_and_prices(n_weeks=55)
        wed = liq.index[50]
        fri = wed + pd.Timedelta(days=2)
        prices.loc[wed, "SPY"] = 500.0
        prices.loc[fri, "SPY"] = 525.0

        data = ae.compute_allocation_data(liq, prices)
        self.assertAlmostEqual(data["px_sig"].loc[wed, "SPY"], 500.0, places=4)
        self.assertAlmostEqual(data["px_exec"].loc[wed, "SPY"], 525.0, places=4)

    def test_sharpe_subtracts_shy_and_sortino_uses_all_weeks(self) -> None:
        idx = pd.date_range("2024-01-03", periods=10, freq="W-WED")
        shy_ret = np.full(10, 0.002)
        spy_ret = np.array([0.0, 0.01, -0.005, 0.012, 0.004, -0.002, 0.008, 0.003, -0.004, 0.006])
        rets = pd.DataFrame(
            {
                "SPY": spy_ret,
                "BTC-USD": spy_ret,
                "GLD": spy_ret,
                "DBC": spy_ret,
                "SHY": shy_ret,
            },
            index=idx,
        )
        w = pd.DataFrame([{"SPY": 1.0, "BTC-USD": 0.0, "GLD": 0.0, "DBC": 0.0, "SHY": 0.0}] * 10, index=idx)
        m = ae._simulate_lump_sum_portfolio(rets, w, rebal_tol=0.15, cost_bps=0.0, rf_returns=rets["SHY"])

        ex = pd.Series(spy_ret[1:] - shy_ret[1:])
        expected_sharpe = (ex.mean() / ex.std()) * np.sqrt(52.0)
        expected_down = np.sqrt(np.mean(np.minimum(ex.values, 0.0) ** 2))
        expected_sortino = (ex.mean() / expected_down) * np.sqrt(52.0)

        self.assertAlmostEqual(m["sharpe"], round(float(expected_sharpe), 2), places=2)
        self.assertAlmostEqual(m["sortino"], round(float(expected_sortino), 2), places=2)

    def test_dynamic_winner_picks_highest_sharpe_not_row_zero(self) -> None:
        rows = [
            {"name": "First", "sharpe": 0.90, "max_dd_pct": -15.0},
            {"name": "Second", "sharpe": 1.45, "max_dd_pct": -12.0},
            {"name": "Third", "sharpe": 1.45, "max_dd_pct": -8.0},
        ]
        marked = ae._mark_dynamic_winner(rows)
        self.assertFalse(marked[0]["is_winner"])
        self.assertFalse(marked[1]["is_winner"])
        self.assertTrue(marked[2]["is_winner"])

    def test_backtest_metrics_ablation_and_stress_checks(self) -> None:
        liq, prices = _make_synthetic_liq_and_prices(n_weeks=90)
        alloc_data = ae.compute_allocation_data(liq, prices)
        bt = ae.run_point_in_time_backtest(liq, alloc_data)

        for key in ("static", "dynamic", "dynamic_no_caution", "pure_sma40", "legacy_v3"):
            m = bt[key]
            self.assertTrue(np.isfinite(m["cagr_pct"]))
            self.assertTrue(np.isfinite(m["sharpe"]))
            self.assertTrue(np.isfinite(m["sortino"]))
            self.assertTrue(np.isfinite(m["calmar"]))
            self.assertTrue(np.isfinite(m["ulcer_index"]))
            self.assertLessEqual(m["max_dd_pct"], 0.0)
            self.assertGreater(m["equity_curve"].iloc[-1], 0.0)

        self.assertEqual(len(bt["model_comparison"]), 4)
        self.assertEqual(sum(1 for r in bt["model_comparison"] if r["is_winner"]), 1)
        self.assertIn("dca_static_rebal", bt)
        self.assertIn("dca_static_bh", bt)
        self.assertIn("high_friction_50bps", bt["stress_checks"])
        self.assertIn("ex_btc", bt["stress_checks"])
        self.assertGreater(len(bt["regime_matrix"]), 0)

    def test_fetch_market_prices_cache_freshness_wall(self) -> None:
        _, prices = _make_synthetic_liq_and_prices(n_weeks=30)
        cache_last = prices.index.max()
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "market_prices.csv"
            prices.to_csv(cache_path, index_label="date", date_format="%Y-%m-%d")

            mock_session = MagicMock()
            mock_resp = MagicMock()
            mock_resp.status_code = 500
            mock_resp.ok = False
            mock_session.get.return_value = mock_resp

            # Fresh cache (3d old) succeeds with fallback note
            with patch("allocation_engine.time.sleep"):
                loaded, note = ae.fetch_market_prices(
                    tickers=ae.ASSET_TICKERS,
                    cache_path=cache_path,
                    session=mock_session,
                    as_of_date=cache_last + pd.Timedelta(days=3),
                )
            self.assertEqual(len(loaded), len(prices))
            self.assertIn("cache", note.lower())

            # Stale cache (20d old) fails loudly
            with patch("allocation_engine.time.sleep"):
                with self.assertRaises(RuntimeError) as ctx:
                    ae.fetch_market_prices(
                        tickers=ae.ASSET_TICKERS,
                        cache_path=cache_path,
                        session=mock_session,
                        as_of_date=cache_last + pd.Timedelta(days=20),
                    )
            self.assertIn("stale", str(ctx.exception).lower())

    def test_fetch_move_series_cache_freshness_wall(self) -> None:
        idx = pd.date_range("2025-01-01", periods=10, freq="B")
        move_df = pd.DataFrame({"move": 85.0 + np.arange(10, dtype=float)}, index=idx)
        move_df.index.name = "date"
        last_ts = idx.max()

        mock_session = MagicMock()
        mock_resp = MagicMock()
        mock_resp.status_code = 500
        mock_resp.ok = False
        mock_session.get.return_value = mock_resp

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "move_history.csv"
            move_df.to_csv(cache_path, index_label="date", date_format="%Y-%m-%d")

            with patch("allocation_engine.time.sleep"):
                loaded, note = ae.fetch_move_series(
                    cache_path=cache_path,
                    session=mock_session,
                    as_of_date=last_ts + pd.Timedelta(days=2),
                )
            self.assertEqual(len(loaded), 10)
            self.assertIn("cached", note.lower())

            # Stale cache (>10d old) returns empty Series for clean full DGS10 fallback
            with patch("allocation_engine.time.sleep"):
                stale_s, stale_note = ae.fetch_move_series(
                    cache_path=cache_path,
                    session=mock_session,
                    as_of_date=last_ts + pd.Timedelta(days=25),
                )
            self.assertTrue(stale_s.empty)
            self.assertIn("fallback", stale_note.lower())

    def test_dashboard_html_has_safe_defaults_and_plain_labels(self) -> None:
        liq, prices = _make_synthetic_liq_and_prices(n_weeks=90, credit_alarm=True, is_provisional=True)
        extra_dates = pd.date_range(liq.index[-1] + pd.Timedelta(days=1), periods=11, freq="D")
        extra_px = pd.DataFrame(
            {t: float(prices.loc[liq.index[-1], t]) for t in ae.ASSET_TICKERS},
            index=extra_dates,
        )
        prices_ext = pd.concat([prices.loc[: liq.index[-1]], extra_px])

        alloc_data = ae.compute_allocation_data(liq, prices_ext)
        bt = ae.run_point_in_time_backtest(liq, alloc_data)
        ticket = ae.build_weekly_action_ticket(liq, alloc_data, data_source_note="Synthetic Test")
        bs = ae.compute_binary_signal(liq, prices_ext)
        bundle = {
            "ticket": ticket,
            "backtest": bt,
            "binary_signal": bs,
            "prices_df": prices_ext,
            "data_source_note": "Synthetic Test",
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            out_html = Path(tmpdir) / "index.html"
            le.export_html_dashboard(liq, output_path=out_html, boj_last_date="2025-07-31", allocation_bundle=bundle)
            content = out_html.read_text(encoding="utf-8")

        drawer_split = content.split('<details class="under-hood">')
        self.assertEqual(len(drawer_split), 2)
        above_fold, inside_drawer = drawer_split

        for text in ("BUY RISK", "6W Broad Liquidity Trend", "Stocks (SPY)", "Crypto (BTC)", "asset-tab", "BOJ Provisional:", "behind market", "What keeps the light Green?", "Credit Watch (info only)", "Money &amp; Bank Credit"):
            self.assertIn(text, above_fold)
        # No input clutter or white Plotly buttons above the fold
        self.assertNotIn("<input", above_fold)
        self.assertNotIn("holding-spy", above_fold)
        self.assertNotIn("updatemenus", above_fold)

        for text in ("Buy-Only DCA Check", "Backtest, not proof", "Without Bitcoin", "After 24% tax", "Howell-inspired", "Plotly.Plots.resize"):
            self.assertIn(text, content)

    def test_binary_signal_and_visual_figure(self) -> None:
        liq, prices = _make_synthetic_liq_and_prices(n_weeks=90, credit_alarm=False, is_provisional=True)
        liq["composite"] = 60.0
        bs_green = ae.compute_binary_signal(liq, prices)
        self.assertTrue(bs_green["is_buy_now"])
        self.assertEqual(bs_green["signal_title"], "BUY RISK ASSETS")
        self.assertEqual(bs_green["streak_weeks"], 90)
        self.assertIn("spy_signal", bs_green["stats"]["buy_only_dca"])
        self.assertIn("btc_signal", bs_green["stats"]["buy_only_dca"])
        self.assertIn("recent_5y", bs_green["stats"]["buy_only_dca"])
        self.assertIn("whipsaw_count", bs_green["stats"])

        # Symmetric 10Y rule: even 3+ consecutive weeks of Credit Watch MUST NOT override Green to Red
        liq_alarm = liq.copy()
        liq_alarm.iloc[-3:, liq_alarm.columns.get_loc("credit_alarm")] = True
        liq_alarm.iloc[-3:, liq_alarm.columns.get_loc("ccc_oas_pct")] = 12.0
        bs_watch = ae.compute_binary_signal(liq_alarm, prices)
        self.assertTrue(bs_watch["is_buy_now"])
        self.assertTrue(bs_watch["credit_alarm_now"])
        self.assertTrue(bs_watch["sustained_credit_alarm_now"])
        self.assertTrue(any("credit watch" in c["label"].lower() and not c["met"] for c in bs_watch["flip_conditions"]))

        # Smoothed 6W EMA crossing below 42 flips Green to Red
        liq_drop = liq.copy()
        liq_drop.iloc[-15:, liq_drop.columns.get_loc("composite")] = 30.0
        bs_drop = ae.compute_binary_signal(liq_drop, prices)
        self.assertFalse(bs_drop["is_buy_now"])
        self.assertLess(bs_drop["smooth_score_now"], 42.0)
        self.assertEqual(bs_drop["signal_title"], "DON'T BUY RISK — PARK CASH")

        # Recovery of 6W EMA back to >= 48 flips Red back to Green
        liq_rec = liq_drop.copy()
        extra_rec = liq_drop.iloc[-12:].copy()
        extra_rec.index = pd.date_range(liq_drop.index[-1] + pd.Timedelta(days=7), periods=12, freq="W-WED")
        extra_rec["composite"] = 70.0
        liq_rec = pd.concat([liq_drop, extra_rec])
        extra_px = prices.iloc[-1:].copy()
        px_rec = pd.concat(
            [prices]
            + [extra_px.set_axis([extra_rec.index[i] + pd.Timedelta(days=2)]) for i in range(len(extra_rec))]
        )
        bs_rec = ae.compute_binary_signal(liq_rec, px_rec)
        self.assertTrue(bs_rec["is_buy_now"])
        self.assertGreaterEqual(bs_rec["smooth_score_now"], 48.0)

        # Verify visual chart builds clean SPY/BTC/raw/smoothed traces with NO white Plotly updatemenus
        for prov_flag, expected_traces in ((True, 9), (False, 8)):
            liq_t = liq.copy()
            liq_t["is_provisional"] = False
            if prov_flag:
                liq_t.iloc[-2:, liq_t.columns.get_loc("is_provisional")] = True
            bs_t = ae.compute_binary_signal(liq_t, prices)
            fig = ae.build_visual_signal_figure(liq_t, prices, bs_t)
            self.assertEqual(len(fig.data), expected_traces)
            self.assertEqual(len(fig.layout.updatemenus), 0)

    def _ticket(self, liq, prices, as_of=None):
        data = ae.compute_allocation_data(liq, prices)
        return ae.build_weekly_action_ticket(liq, data, as_of_date=as_of)

    def test_old_stock_price_blocks_orders_even_when_bitcoin_is_fresh(self) -> None:
        liq, prices = _make_synthetic_liq_and_prices(n_weeks=60)
        last = prices.index[-1]
        self.assertEqual(self._ticket(liq, prices, last)["block_reasons"], [])
        prices.loc[last - pd.Timedelta(days=4):, "SPY"] = np.nan  # SPY now 5 days old, BTC current
        ticket = self._ticket(liq, prices, last)
        self.assertEqual(len(ticket["block_reasons"]), 1)
        self.assertIn("SPY", ticket["block_reasons"][0])
        self.assertIn("BLOCKED", ticket["action_status"])
        self.assertEqual(ticket["oldest_price_date"], (last - pd.Timedelta(days=5)).strftime("%Y-%m-%d"))

    def test_trend_confirms_only_on_wednesday_closes(self) -> None:
        liq, prices = _make_synthetic_liq_and_prices(n_weeks=60, credit_alarm=False)
        last = liq.index[-1]
        prices["SPY"] = 400.0 * (1.001 ** np.arange(len(prices)))
        prices.loc[last:, "SPY"] = 100.0  # below average from the last H.4.1 Wednesday onward
        flag = lambda p: next(a for a in self._ticket(liq, p)["assets"] if a["ticker"] == "SPY")["downtrend_2wk"]
        for days in range(1, 8):  # Thursday to the next Wednesday, which is not finished yet
            self.assertFalse(flag(prices.loc[: last + pd.Timedelta(days=days)]), days)
        extra = prices.iloc[[-1]].copy()
        extra.index = [last + pd.Timedelta(days=8)]
        self.assertTrue(flag(pd.concat([prices.loc[: last + pd.Timedelta(days=7)], extra])))

    def test_single_asset_limit_triggers_rebalance(self) -> None:
        tgt = np.array([0.159, 0.016, 0.125, 0.075, 0.625])
        cur = np.array([0.159, 0.160, 0.125, 0.075, 0.481])
        self.assertTrue(ae.needs_rebalance(cur, tgt, 0.15))
        self.assertFalse(ae.needs_rebalance(cur, tgt, 0.15, use_asset_limit=False))
        near = np.array([0.159, 0.060, 0.125, 0.075, 0.581])  # over 2x target but under +5 points
        self.assertFalse(ae.needs_rebalance(near, tgt, 0.15))

    def test_tax_reduces_return_only_when_gains_are_realized(self) -> None:
        liq, prices = _make_synthetic_liq_and_prices(n_weeks=90)
        idx = liq.index
        rets = prices.loc[idx].pct_change().fillna(0.0)
        hold = pd.DataFrame([{"SPY": 1.0, "BTC-USD": 0.0, "GLD": 0.0, "DBC": 0.0, "SHY": 0.0}] * 90, index=idx)
        sim = lambda w, r: ae._simulate_lump_sum_portfolio(rets, w, 0.15, 0.0, tax_rate=r)["equity_curve"].iloc[-1]
        self.assertAlmostEqual(sim(hold, 0.24), sim(hold, 0.0), places=8)
        switch = hold.copy()
        switch.loc[idx[60]:, ["SPY", "SHY"]] = [0.0, 1.0]
        gain = (1 + rets["SPY"].iloc[1:61]).prod() * 100 - 100
        self.assertGreater(gain, 0)
        after = (1 + rets["SHY"].iloc[61:]).prod()
        year_end = max(i for i in range(60, 90) if idx[i].year == idx[60].year)
        self.assertAlmostEqual(sim(switch, 0.0) - sim(switch, 0.24),
                               gain * 0.24 * (1 + rets["SHY"].iloc[year_end + 1:]).prod(), places=6)
        self.assertGreater(after, 0)

    def test_ticket_log_appends_every_ticket(self) -> None:
        liq, prices = _make_synthetic_liq_and_prices(n_weeks=60)
        ticket = self._ticket(liq, prices)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "ticket_log.csv"
            ae.append_ticket_log(ticket, "2026-01-01 23:00", path)
            ae.append_ticket_log(ticket, "2026-01-08 23:00", path)
            log = pd.read_csv(path)
        self.assertEqual(len(log), 2)
        cols = [c for c in log.columns if c.endswith("_target_pct")]
        self.assertAlmostEqual(float(log.loc[0, cols].sum()), 100.0, places=1)

    @unittest.skipUnless(shutil.which("node"), "Node.js not installed")
    def test_page_calculator(self) -> None:
        """Run the page's real script: block, confirm, sell-limit, do-nothing and no-repeat rules."""
        liq, prices = _make_synthetic_liq_and_prices(n_weeks=60)
        ticket = self._ticket(liq, prices)
        for a, w in zip(ticket["assets"], (0.159, 0.016, 0.125, 0.075, 0.625)):
            a["target_weight"] = a["caution_weight"] = w

        def run(block=(), built=None, **kw):
            ticket["block_reasons"] = list(block)
            _, script = le._render_action_and_calculator_section(
                {"ticket": ticket}, built or datetime.now(timezone.utc))
            js = script.replace("<script>", "").replace("</script>", "")
            out = subprocess.run(["node", "-e", _NODE_HARNESS], input=json.dumps({"js": js, **kw}),
                                 capture_output=True, text=True, encoding="utf-8", timeout=30)
            self.assertEqual(out.returncode, 0, out.stderr)
            return json.loads(out.stdout)

        on_target = [15900, 1600, 12500, 7500, 62500]
        r = run(h=on_target, cash=0, confirm=True)
        self.assertEqual(r["title"], "Today: do nothing")
        self.assertTrue(r["doneDisabled"])

        r = run(h=on_target, cash=1000, confirm=False)
        self.assertIn("tick the box", r["title"])
        self.assertNotRegex(r["title"] + r["orders"], "BUY|SELL|Buy|Sell")

        r = run(h=on_target, cash=1000, confirm=True, done=True)
        self.assertIn("BUY", r["title"])
        self.assertNotIn("SELL", r["title"])
        self.assertEqual(r["afterDone"], "Today: do nothing")
        self.assertAlmostEqual(r["totalAfter"], 101000, delta=0.1)

        r = run(h=[15900, 16000, 12500, 7500, 48100], cash=0, confirm=True, done=True)
        self.assertIn("SELL BTC-USD $14,400", r["title"])
        self.assertIn("BUY SHY $14,400", r["title"])
        self.assertEqual(r["afterDone"], "Today: do nothing")

        old = datetime.now(timezone.utc) - timedelta(days=8)
        for blocked in (run(h=on_target, cash=1000, confirm=True, built=old),
                        run(h=on_target, cash=1000, confirm=True, block=["SPY price is 9 days old"])):
            self.assertEqual(blocked["title"], "Do not trade from this page")
            self.assertTrue(blocked["doneDisabled"])
            self.assertNotRegex(blocked["orders"], "Buy|Sell")

        r = run(h=on_target, cash=1000, saved="2020-01-01")  # confirmed on an earlier day
        self.assertIn("tick the box", r["title"])
        self.assertIn("Fix a number", run(h=[-5, 0, 0, 0, 0], cash=0, confirm=True)["title"])


_NODE_HARNESS = r"""
const inp = JSON.parse(require("fs").readFileSync(0, "utf8")), E = {}, ids = ["spy", "btc_usd", "gld", "dbc", "shy"];
const $ = function(id) { return E[id] = E[id] || { value: "0", L: {}, addEventListener(n, f) { this.L[n] = f; } }; };
let store = inp.saved ? JSON.stringify({ confirmedOn: inp.saved }) : null;
global.localStorage = { getItem: function() { return store; }, setItem: function(_k, v) { store = v; } };
global.document = { getElementById: $, addEventListener() {}, querySelectorAll: function() { return []; } };
global.setInterval = function() {};
$("caution-toggle").checked = true;
ids.forEach(function(k, i) { $("holding-" + k).value = String(inp.h[i]); });
$("deposit-input").value = String(inp.cash);
eval(inp.js);
if (inp.confirm) { $("confirm-toggle").checked = true; $("confirm-toggle").L.change(); }
const r = { title: $("today-title").textContent, doneDisabled: $("done-btn").disabled,
  orders: ids.map(function(k) { return $("trade-order-" + k).textContent; }).join("|") };
if (inp.done) {
  $("done-btn").L.click();
  r.afterDone = $("today-title").textContent;
  r.totalAfter = ids.reduce(function(a, k) { return a + Number($("holding-" + k).value); }, 0);
}
console.log(JSON.stringify(r));
"""


if __name__ == "__main__":
    unittest.main()
