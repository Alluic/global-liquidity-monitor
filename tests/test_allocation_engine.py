"""Unit tests for the V3 Liquidity + Guppy (GMMA) + ROC Allocation Engine & Cockpit."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

import allocation_engine as ae
import liquidity_engine as le


def _make_synthetic_liq_and_prices(
    n_weeks: int = 90,
    credit_alarm: bool = True,
    inflection_score: float = 52.0,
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
            "smb_6m_roc_pct": 1.8,
            "smb_3m_roc_pct": 0.9,
            "move_index": 88.5,
            "collateral_mult": 1.0 / 1.885,
            "cm_6m_roc_pct": 2.4,
            "cm_3m_roc_pct": 1.1,
            "nfci_leverage": -0.02,
            "nfci_lev_26w_chg": -0.01,
            "baa10y_pct": 1.6,
            "nfci": -0.4,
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
            "inflection_score": inflection_score,
            "stress_score": 50.0,
            "composite": 52.75,
            "is_provisional": False,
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
    def test_gmma_and_roc_trend_multiplier_scales_bull_vs_bear(self) -> None:
        liq, prices = _make_synthetic_liq_and_prices(n_weeks=90, credit_alarm=False)
        liq["regime"] = "Expansion (Risk-On)"
        td = np.arange(len(prices), dtype=float)
        # Steady uptrend for SPY, steady downtrend for BTC-USD, steady uptrend for GLD/DBC
        prices["SPY"] = 400.0 * (1.001 ** td)
        prices["BTC-USD"] = 80000.0 * (0.9985 ** td)
        prices["GLD"] = 180.0 * (1.0005 ** td)
        prices["DBC"] = 20.0 * (1.0005 ** td)

        data = ae.compute_allocation_data(liq, prices)
        last = liq.index[-1]

        self.assertAlmostEqual(data["gmma_order"].loc[last, "SPY"], 1.0, places=4)
        self.assertAlmostEqual(data["trend_mult"].loc[last, "SPY"], 1.0, places=4)
        self.assertAlmostEqual(data["gmma_order"].loc[last, "BTC-USD"], 0.0, places=4)
        self.assertAlmostEqual(data["trend_mult"].loc[last, "BTC-USD"], 0.0, places=4)
        self.assertAlmostEqual(data["target_weights"].loc[last, "BTC-USD"], 0.0, places=4)
        self.assertAlmostEqual(data["target_weights"].loc[last].sum(), 1.0, places=6)

    def test_inflection_rescue_upgrades_stress_to_neutral(self) -> None:
        liq_hi, prices = _make_synthetic_liq_and_prices(n_weeks=70, credit_alarm=False, inflection_score=75.0)
        liq_hi["regime"] = "Stress / Risk-Off"
        data_hi = ae.compute_allocation_data(liq_hi, prices)
        last = liq_hi.index[-1]
        self.assertTrue(bool(data_hi["inflection_rescued"].loc[last]))
        self.assertEqual(data_hi["effective_regimes"].loc[last], "Neutral / Chop")

        liq_lo, _ = _make_synthetic_liq_and_prices(n_weeks=70, credit_alarm=False, inflection_score=65.0)
        liq_lo["regime"] = "Stress / Risk-Off"
        data_lo = ae.compute_allocation_data(liq_lo, prices)
        self.assertFalse(bool(data_lo["inflection_rescued"].loc[last]))
        self.assertEqual(data_lo["effective_regimes"].loc[last], "Stress / Risk-Off")

    def test_leader_rotation_recycles_cash_only_when_safe(self) -> None:
        liq_safe, prices = _make_synthetic_liq_and_prices(n_weeks=90, credit_alarm=False)
        liq_safe["regime"] = "Neutral / Chop"
        td = np.arange(len(prices), dtype=float)
        # SPY & GLD roaring bull, BTC & DBC steady bear -> freed BTC/DBC cash rotates into SPY & GLD
        prices["SPY"] = 400.0 * (1.0012 ** td)
        prices["GLD"] = 180.0 * (1.0010 ** td)
        prices["BTC-USD"] = 80000.0 * (0.9980 ** td)
        prices["DBC"] = 30.0 * (0.9980 ** td)

        data_safe = ae.compute_allocation_data(liq_safe, prices)
        last = liq_safe.index[-1]
        self.assertGreater(data_safe["leader_boosts"].loc[last, "SPY"], 0.0)
        self.assertGreater(data_safe["leader_boosts"].loc[last, "GLD"], 0.0)
        self.assertAlmostEqual(data_safe["leader_boosts"].loc[last, "BTC-USD"], 0.0, places=6)
        self.assertAlmostEqual(data_safe["target_weights"].loc[last].sum(), 1.0, places=6)

        # Credit Alarm active -> leader rotation MUST shut off
        liq_alarm = liq_safe.copy()
        liq_alarm["credit_alarm"] = True
        data_alarm = ae.compute_allocation_data(liq_alarm, prices)
        self.assertAlmostEqual(data_alarm["leader_boosts"].loc[last].sum(), 0.0, places=6)

        # Stress regime (with inflection < 70) -> leader rotation MUST shut off
        liq_stress = liq_safe.copy()
        liq_stress["regime"] = "Stress / Risk-Off"
        liq_stress["inflection_score"] = 30.0
        data_stress = ae.compute_allocation_data(liq_stress, prices)
        self.assertAlmostEqual(data_stress["leader_boosts"].loc[last].sum(), 0.0, places=6)

    def test_point_in_time_execution_lag_uses_friday_close(self) -> None:
        liq, prices = _make_synthetic_liq_and_prices(n_weeks=55)
        wed = liq.index[50]
        fri = wed + pd.Timedelta(days=2)
        prices.loc[wed, "SPY"] = 500.0
        prices.loc[fri, "SPY"] = 525.0

        data = ae.compute_allocation_data(liq, prices)
        self.assertAlmostEqual(data["px_sig"].loc[wed, "SPY"], 500.0, places=4)
        self.assertAlmostEqual(data["px_exec"].loc[wed, "SPY"], 525.0, places=4)

    def test_caution_weights_sum_to_one_and_never_negative(self) -> None:
        base = ae.REGIME_BASE_WEIGHTS["Neutral / Chop"]
        caut = ae.compute_caution_weights(base, credit_alarm=True, regime="Neutral / Chop")
        self.assertAlmostEqual(sum(caut.values()), 1.0, places=6)
        self.assertTrue(all(v >= 0.0 for v in caut.values()))
        self.assertAlmostEqual(caut["SPY"] + caut["BTC-USD"], base["SPY"] + base["BTC-USD"] - 0.10, places=6)
        self.assertAlmostEqual(caut["SHY"], base["SHY"] + 0.05, places=6)
        self.assertAlmostEqual(caut["GLD"], base["GLD"] + 0.05, places=6)

        stress_base = ae.REGIME_BASE_WEIGHTS["Stress / Risk-Off"]
        stress_caut = ae.compute_caution_weights(stress_base, credit_alarm=True, regime="Stress / Risk-Off")
        self.assertEqual(stress_caut, stress_base)

        tiny = {"SPY": 0.04, "BTC-USD": 0.02, "GLD": 0.30, "DBC": 0.14, "SHY": 0.50}
        tiny_caut = ae.compute_caution_weights(tiny, credit_alarm=True, regime="Contraction (Headwind)")
        self.assertAlmostEqual(tiny_caut["SPY"] + tiny_caut["BTC-USD"], 0.0, places=6)
        self.assertAlmostEqual(sum(tiny_caut.values()), 1.0, places=6)

    def test_backtest_metrics_and_active_dca(self) -> None:
        liq, prices = _make_synthetic_liq_and_prices(n_weeks=90)
        alloc_data = ae.compute_allocation_data(liq, prices)
        bt = ae.run_point_in_time_backtest(liq, alloc_data)

        for key in ("static", "dynamic", "v2_sma40", "pure_gmma_roc"):
            m = bt[key]
            self.assertTrue(np.isfinite(m["cagr_pct"]))
            self.assertTrue(np.isfinite(m["sharpe"]))
            self.assertTrue(np.isfinite(m["sortino"]))
            self.assertTrue(np.isfinite(m["calmar"]))
            self.assertTrue(np.isfinite(m["ulcer_index"]))
            self.assertLessEqual(m["max_dd_pct"], 0.0)
            self.assertGreater(m["equity_curve"].iloc[-1], 0.0)

        self.assertEqual(len(bt["model_comparison"]), 4)
        self.assertGreater(bt["dca_active"]["ending_value"], 0.0)
        self.assertGreaterEqual(bt["dca_active"]["rebal_events"], 0)
        self.assertGreater(len(bt["regime_matrix"]), 0)

    def test_fetch_market_prices_falls_back_to_cache_on_error(self) -> None:
        _, prices = _make_synthetic_liq_and_prices(n_weeks=30)
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "market_prices.csv"
            prices.to_csv(cache_path, index_label="date", date_format="%Y-%m-%d")

            mock_session = MagicMock()
            mock_resp = MagicMock()
            mock_resp.status_code = 500
            mock_resp.ok = False
            mock_session.get.return_value = mock_resp

            with patch("allocation_engine.time.sleep"):
                loaded, note = ae.fetch_market_prices(
                    tickers=ae.ASSET_TICKERS,
                    cache_path=cache_path,
                    session=mock_session,
                )
            self.assertEqual(len(loaded), len(prices))
            self.assertIn("cache", note.lower())

    def test_fetch_move_series_falls_back_to_cache_and_empty(self) -> None:
        idx = pd.date_range("2025-01-01", periods=10, freq="B")
        move_df = pd.DataFrame({"move": 85.0 + np.arange(10, dtype=float)}, index=idx)
        move_df.index.name = "date"

        mock_session = MagicMock()
        mock_resp = MagicMock()
        mock_resp.status_code = 500
        mock_resp.ok = False
        mock_session.get.return_value = mock_resp

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "move_history.csv"
            move_df.to_csv(cache_path, index_label="date", date_format="%Y-%m-%d")
            with patch("allocation_engine.time.sleep"):
                loaded, note = ae.fetch_move_series(cache_path=cache_path, session=mock_session)
            self.assertEqual(len(loaded), 10)
            self.assertIn("cached", note.lower())

            empty_cache = Path(tmpdir) / "missing_move.csv"
            with patch("allocation_engine.time.sleep"):
                empty_s, fb_note = ae.fetch_move_series(cache_path=empty_cache, session=mock_session)
            self.assertTrue(empty_s.empty)
            self.assertIn("fallback", fb_note.lower())

    def test_dashboard_html_renders_cockpit_and_calculator(self) -> None:
        liq, prices = _make_synthetic_liq_and_prices(n_weeks=90)
        alloc_data = ae.compute_allocation_data(liq, prices)
        bt = ae.run_point_in_time_backtest(liq, alloc_data)
        ticket = ae.build_weekly_action_ticket(liq, alloc_data, data_source_note="Synthetic Test")
        bundle = {"ticket": ticket, "backtest": bt, "data_source_note": "Synthetic Test"}

        with tempfile.TemporaryDirectory() as tmpdir:
            out_html = Path(tmpdir) / "index.html"
            le.export_html_dashboard(liq, output_path=out_html, boj_last_date="2025-07-31", allocation_bundle=bundle)
            content = out_html.read_text(encoding="utf-8")

        self.assertIn("Global Liquidity &amp; Capital Allocation Cockpit", content)
        self.assertIn("Guppy + ROC Signal", content)
        self.assertIn("Strategy Ablation: Why Liquidity + Guppy + ROC?", content)
        self.assertIn("deposit-input", content)
        self.assertIn("caution-toggle", content)
        self.assertIn("CREDIT ALARM ACTIVE", content)
        self.assertIn("10-Year Point-in-Time Historical Proof", content)
        self.assertIn("13-Week Forward Return Matrix", content)
        self.assertNotIn("Avoid Tax Drag", content)
        self.assertNotIn("taxable-friendly", content.lower())


if __name__ == "__main__":
    unittest.main()
