"""Unit tests for the Howell Balance-Sheet Capacity (V4) liquidity engine."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

import liquidity_engine as le


def _make_synthetic_raw(n_weeks: int = 120) -> dict[str, pd.Series]:
    dates = pd.date_range("2024-01-03", periods=n_weeks, freq="W-WED")
    daily_dates = pd.date_range(dates[0], dates[-1], freq="B")
    t = np.arange(n_weeks, dtype=float)
    td = np.arange(len(daily_dates), dtype=float)
    return {
        "WALCL": pd.Series(7_000_000.0 + t * 1000.0, index=dates),         # Millions USD
        "WDTGAL": pd.Series(800_000.0, index=dates),                        # Millions USD
        "RRPONTSYD": pd.Series(200.0, index=dates),                         # Billions USD
        "ECBASSETSW": pd.Series(6_000_000.0, index=dates),                  # Millions EUR
        "DEXUSEU": pd.Series(1.10, index=dates),                            # USD per EUR
        "JPNASSETS": pd.Series(6_500_000.0, index=dates),                   # 100M JPY
        "DEXJPUS": pd.Series(150.0, index=dates),                           # JPY per USD
        "WMTSECL1": pd.Series(2_500_000.0 + t * 500.0, index=dates),        # Millions USD
        "WRMFNS": pd.Series(3_000.0 + t * 2.0, index=dates),                # Billions USD
        "TOTBKCR": pd.Series(20_000.0 + t * 15.0, index=dates),             # Billions USD
        "NFCILEVERAGE": pd.Series(-0.05 + 0.04 * np.sin(t / 7.0), index=dates),
        "BAA10Y": pd.Series(1.5 + 0.3 * np.sin(t / 6.0), index=dates),
        "NFCI": pd.Series(-0.4 + 0.1 * np.cos(t / 6.0), index=dates),
        "DTWEXBGS": pd.Series(115.0 * (1.002 ** t), index=dates),           # Constant % uptrend
        "DGS10": pd.Series(4.0 + 0.25 * np.sin(td / 12.0) + 0.03 * np.cos(td / 3.0), index=daily_dates),
        "BAMLH0A3HYC": pd.Series(8.0, index=dates),
        "SOFR": pd.Series(4.5, index=dates),
        "DFF": pd.Series(4.45, index=dates),
        "SOFRVOL": pd.Series(3_200.0, index=dates),
    }


class TestLiquidityEngine(unittest.TestCase):
    def test_unit_conversions_and_g3_sum(self) -> None:
        raw = _make_synthetic_raw(n_weeks=90)
        df = le.build_liquidity_dataset(raw, check_freshness=True, apply_publication_lags=False)
        row = df.iloc[-1]

        expected_fed = (7_000_000.0 + 89 * 1000.0) / 1000.0
        expected_us = expected_fed - 800.0 - 200.0
        expected_ecb = 6_000.0 * 1.10
        expected_boj = (6_500_000.0 / 10.0) / 150.0
        expected_g3 = expected_us + expected_ecb + expected_boj

        self.assertAlmostEqual(row["us_net_liq_bn"], expected_us, places=2)
        self.assertAlmostEqual(row["ecb_usd_bn"], expected_ecb, places=2)
        self.assertAlmostEqual(row["boj_usd_bn"], expected_boj, places=2)
        self.assertAlmostEqual(row["g3_liquidity_bn"], expected_g3, places=2)

    def test_publication_lags_shift_series_forward(self) -> None:
        raw = _make_synthetic_raw(n_weeks=100)
        dates = raw["WALCL"].index
        # Make JPNASSETS, WRMFNS, and DTWEXBGS strictly rising so shifted values are strictly lower
        t = np.arange(len(dates), dtype=float)
        raw["JPNASSETS"] = pd.Series(6_000_000.0 + t * 50_000.0, index=dates)
        raw["WRMFNS"] = pd.Series(2_500.0 + t * 25.0, index=dates)
        raw["TOTBKCR"] = pd.Series(19_000.0 + t * 50.0, index=dates)
        raw["DTWEXBGS"] = pd.Series(100.0 + t * 0.5, index=dates)

        df_nolag = le.build_liquidity_dataset(raw, check_freshness=True, apply_publication_lags=False)
        df_lag = le.build_liquidity_dataset(raw, check_freshness=True, apply_publication_lags=True)

        self.assertLess(float(df_lag["boj_usd_bn"].iloc[-1]), float(df_nolag["boj_usd_bn"].iloc[-1]))
        self.assertLess(float(df_lag["mmf_shadow_bn"].iloc[-1]), float(df_nolag["mmf_shadow_bn"].iloc[-1]))
        self.assertLess(float(df_lag["bank_credit_bn"].iloc[-1]), float(df_nolag["bank_credit_bn"].iloc[-1]))
        self.assertLess(float(df_lag["broad_usd"].iloc[-1]), float(df_nolag["broad_usd"].iloc[-1]))

    def test_howell_composite_weights_and_no_move_splicing(self) -> None:
        raw = _make_synthetic_raw(n_weeks=120)
        dates = raw["WALCL"].index
        move_s = pd.Series(90.0 + 15.0 * np.sin(np.arange(len(dates)) / 5.0), index=dates, name="move")

        df_mv = le.build_liquidity_dataset(raw, check_freshness=True, move_series=move_s)
        row = df_mv.iloc[-1]
        expected_smb = row["g3_liquidity_bn"] + row["foreign_custody_bn"] + row["mmf_shadow_bn"]
        expected_broad = expected_smb + row["bank_credit_bn"]
        expected_cm = 1.0 / (1.0 + row["move_index"] / 100.0)
        expected_comp = (
            0.45 * row["smb_score"]
            + 0.30 * row["capacity_score"]
            + 0.25 * row["plumbing_score"]
        )
        self.assertEqual(df_mv.attrs.get("move_source"), "^MOVE")
        self.assertAlmostEqual(row["shadow_monetary_base_bn"], expected_smb, places=2)
        self.assertAlmostEqual(row["broad_liquidity_bn"], expected_broad, places=2)
        self.assertTrue(np.isfinite(row["baa_13w_chg"]))
        self.assertTrue(np.isfinite(row["nfci_13w_chg"]))
        self.assertTrue(np.isfinite(row["move_13w_chg"]))
        self.assertAlmostEqual(row["collateral_mult"], expected_cm, places=6)
        self.assertAlmostEqual(row["composite"], expected_comp, places=6)
        self.assertAlmostEqual(row["move_index"], float(move_s.iloc[-1]), places=4)
        self.assertAlmostEqual(row["impulse_score"], row["smb_score"], places=6)
        self.assertAlmostEqual(row["stress_score"], row["plumbing_score"], places=6)

        # Without ^MOVE, switches across the ENTIRE series to 20D realized DGS10 yield vol
        df_fb = le.build_liquidity_dataset(raw, check_freshness=True, move_series=None)
        self.assertEqual(df_fb.attrs.get("move_source"), "DGS10 20D Vol (Full Fallback)")
        np.testing.assert_allclose(df_fb["move_index"].values, df_fb["dgs10_vol_bps"].values, rtol=1e-6, atol=1e-6)

        # Stale ^MOVE tail (missing last 5 weeks) MUST NOT splice scales — falls back fully to DGS10 vol
        move_stale = move_s.iloc[:-5]
        df_stale = le.build_liquidity_dataset(raw, check_freshness=True, move_series=move_stale)
        self.assertEqual(df_stale.attrs.get("move_source"), "DGS10 20D Vol (Full Fallback)")
        np.testing.assert_allclose(df_stale["move_index"].values, df_stale["dgs10_vol_bps"].values, rtol=1e-6, atol=1e-6)

        # Partial ^MOVE coverage (<90%) MUST NOT splice scales — falls back fully to DGS10 vol
        move_partial = move_s.iloc[-50:]
        df_partial = le.build_liquidity_dataset(raw, check_freshness=True, move_series=move_partial)
        self.assertEqual(df_partial.attrs.get("move_source"), "DGS10 20D Vol (Full Fallback)")
        np.testing.assert_allclose(df_partial["move_index"].values, df_partial["dgs10_vol_bps"].values, rtol=1e-6, atol=1e-6)

    def test_rolling_percentile_rank_ties_nans_invert(self) -> None:
        s = pd.Series([10.0, 20.0, np.nan, 20.0, 30.0])
        pct = le.rolling_percentile_rank(s, window=5, min_periods=3, invert=False)
        inv = le.rolling_percentile_rank(s, window=5, min_periods=3, invert=True)

        self.assertTrue(pd.isna(pct.iloc[0]))
        self.assertAlmostEqual(pct.iloc[3], (2.5 / 3.0) * 100.0, places=4)
        self.assertAlmostEqual(inv.iloc[3], 100.0 - pct.iloc[3], places=4)
        self.assertAlmostEqual(pct.iloc[4], 100.0, places=4)
        self.assertAlmostEqual(inv.iloc[4], 0.0, places=4)

    def test_stress_score_no_silent_drift_when_component_missing(self) -> None:
        for sid in ("NFCI", "DGS10", "NFCILEVERAGE", "WRMFNS", "TOTBKCR"):
            raw_miss = _make_synthetic_raw(n_weeks=100)
            raw_miss[sid] = raw_miss[sid].iloc[-10:]
            self.assertTrue(
                le.build_liquidity_dataset(raw_miss, check_freshness=False).empty,
                f"Expected empty dataset when {sid} is truncated",
            )

    def test_classify_regime_boundaries(self) -> None:
        self.assertEqual(
            le.classify_regime(pd.Series({"stress_score": 10.0, "composite": 70.0})),
            "Stress / Risk-Off",
        )
        self.assertEqual(
            le.classify_regime(pd.Series({"stress_score": 18.0, "composite": 45.0})),
            "Stress / Risk-Off",
        )
        self.assertEqual(
            le.classify_regime(pd.Series({"stress_score": 18.0, "composite": 62.0})),
            "Expansion (Risk-On)",
        )
        self.assertEqual(
            le.classify_regime(pd.Series({"stress_score": 50.0, "composite": 35.0})),
            "Contraction (Headwind)",
        )
        self.assertEqual(
            le.classify_regime(pd.Series({"stress_score": 50.0, "composite": 50.0})),
            "Neutral / Chop",
        )

    def test_confirmed_regimes_hysteresis_and_acute_stress(self) -> None:
        dates = pd.date_range("2025-01-01", periods=9, freq="W-WED")
        test_df = pd.DataFrame(
            {
                "composite":    [65.0, 57.0, 50.0, 62.0, 35.0, 35.0, 42.0, 48.0, 65.0],
                "stress_score": [60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 10.0],
            },
            index=dates,
        )
        out = le.classify_confirmed_regimes(test_df)
        self.assertEqual(out["regime"].iloc[0], "Expansion (Risk-On)")
        self.assertEqual(out["regime"].iloc[1], "Expansion (Risk-On)")
        self.assertEqual(out["regime"].iloc[2], "Expansion (Risk-On)")
        self.assertEqual(out["regime"].iloc[3], "Expansion (Risk-On)")
        self.assertEqual(out["regime"].iloc[4], "Expansion (Risk-On)")
        self.assertEqual(out["regime"].iloc[5], "Contraction (Headwind)")
        self.assertTrue(bool(out["regime_changed"].iloc[5]))
        self.assertEqual(out["regime"].iloc[6], "Contraction (Headwind)")
        self.assertEqual(out["regime"].iloc[8], "Stress / Risk-Off")
        self.assertTrue(bool(out["regime_changed"].iloc[8]))

    def test_credit_alarm_triggers_and_nan_safety(self) -> None:
        raw_high_ccc = _make_synthetic_raw(n_weeks=90)
        raw_high_ccc["BAMLH0A3HYC"] = pd.Series(11.2, index=raw_high_ccc["WALCL"].index)
        df_ccc = le.build_liquidity_dataset(raw_high_ccc, check_freshness=True)
        self.assertTrue(bool(df_ccc["credit_alarm"].iloc[-1]))

        raw_high_sofr = _make_synthetic_raw(n_weeks=90)
        raw_high_sofr["SOFR"] = pd.Series(4.70, index=raw_high_sofr["WALCL"].index)
        raw_high_sofr["DFF"] = pd.Series(4.50, index=raw_high_sofr["WALCL"].index)
        df_sofr = le.build_liquidity_dataset(raw_high_sofr, check_freshness=True)
        self.assertTrue(bool(df_sofr["credit_alarm"].iloc[-1]))

        raw_missing = _make_synthetic_raw(n_weeks=90)
        raw_missing["BAMLH0A3HYC"] = pd.Series(dtype="float64")
        raw_missing["SOFR"] = pd.Series(dtype="float64")
        raw_missing["DFF"] = pd.Series(dtype="float64")
        df_miss = le.build_liquidity_dataset(raw_missing, check_freshness=True)
        self.assertFalse(bool(df_miss["credit_alarm"].iloc[-1]))

    def test_validate_freshness_fails_loudly_on_stale_series_and_walcl_clock(self) -> None:
        raw = _make_synthetic_raw(n_weeks=40)
        walcl_last = raw["WALCL"].index.max()

        # Wall-clock check: 10d passes (holiday tolerance), 20d fails loudly
        le.validate_freshness(raw, as_of_date=walcl_last + pd.Timedelta(days=10))
        with self.assertRaises(RuntimeError) as ctx_clk:
            le.validate_freshness(raw, as_of_date=walcl_last + pd.Timedelta(days=20))
        self.assertIn("WALCL", str(ctx_clk.exception))

        raw_baa = _make_synthetic_raw(n_weeks=40)
        raw_baa["BAA10Y"] = raw_baa["BAA10Y"].iloc[:-5]
        with self.assertRaises(RuntimeError) as ctx:
            le.validate_freshness(raw_baa)
        self.assertIn("BAA10Y", str(ctx.exception))

        raw_dgs10 = _make_synthetic_raw(n_weeks=40)
        raw_dgs10["DGS10"] = raw_dgs10["DGS10"].iloc[:-20]
        with self.assertRaises(RuntimeError) as ctx_dgs:
            le.validate_freshness(raw_dgs10)
        self.assertIn("DGS10", str(ctx_dgs.exception))

        raw_boj = _make_synthetic_raw(n_weeks=40)
        raw_boj["JPNASSETS"] = raw_boj["JPNASSETS"].iloc[:-12]
        with self.assertRaises(RuntimeError) as ctx2:
            le.validate_freshness(raw_boj)
        self.assertIn("JPNASSETS", str(ctx2.exception))

        raw_mmf_ok = _make_synthetic_raw(n_weeks=40)
        raw_mmf_ok["WRMFNS"] = raw_mmf_ok["WRMFNS"].iloc[:-8]
        le.validate_freshness(raw_mmf_ok)

        raw_mmf_stale = _make_synthetic_raw(n_weeks=40)
        raw_mmf_stale["WRMFNS"] = raw_mmf_stale["WRMFNS"].iloc[:-10]
        with self.assertRaises(RuntimeError) as ctx3:
            le.validate_freshness(raw_mmf_stale)
        self.assertIn("WRMFNS", str(ctx3.exception))

        for sid in ("WMTSECL1", "NFCILEVERAGE", "TOTBKCR"):
            raw_stale = _make_synthetic_raw(n_weeks=40)
            raw_stale[sid] = raw_stale[sid].iloc[:-5]
            with self.assertRaises(RuntimeError) as ctx_w:
                le.validate_freshness(raw_stale)
            self.assertIn(sid, str(ctx_w.exception))

    def test_h6_calendar_matches_real_releases_and_never_trips_freshness(self) -> None:
        # (observation, release) pairs seen on FRED
        for obs, released in (("2026-10-05", "2026-10-27"), ("2026-11-30", "2026-12-22"), ("2026-03-02", "2026-03-24")):
            got = le.h6_available_dates(pd.DatetimeIndex([obs]))[0]
            self.assertEqual(got, pd.Timestamp(released))
        obs = pd.date_range("2021-02-01", "2030-12-30", freq="W-MON")
        avail = le.h6_available_dates(obs)
        self.assertTrue(avail.is_monotonic_increasing)
        for wed in pd.date_range("2021-04-07", "2030-11-27", freq="W-WED"):
            age = (wed - obs[avail <= wed].max()).days
            self.assertLessEqual(age, le.MAX_LAGGED_WEEKLY_STALE_DAYS)

    def test_provisional_flag_follows_unshifted_boj_last_date(self) -> None:
        raw = _make_synthetic_raw(n_weeks=90)
        raw["JPNASSETS"] = raw["JPNASSETS"].iloc[:-3]
        df = le.build_liquidity_dataset(raw, check_freshness=True, apply_publication_lags=True)
        self.assertEqual(int(df["is_provisional"].sum()), 3)
        self.assertTrue(bool(df["is_provisional"].iloc[-1]))
        self.assertFalse(bool(df["is_provisional"].iloc[-4]))

    def test_fetch_error_sanitizes_api_key(self) -> None:
        secret_key = "SUPER_SECRET_TEST_KEY_123456"
        mock_session = MagicMock()
        mock_resp = MagicMock()
        mock_resp.status_code = 403
        mock_resp.ok = False
        mock_session.get.return_value = mock_resp

        with self.assertRaises(RuntimeError) as ctx:
            le.fetch_fred_series(mock_session, "WALCL", secret_key)
        self.assertNotIn(secret_key, str(ctx.exception))
        self.assertIn("403", str(ctx.exception))

    def test_main_propagates_allocation_failure(self) -> None:
        raw = _make_synthetic_raw(n_weeks=90)
        walcl_last = raw["WALCL"].index.max()

        with (
            patch.object(le, "get_api_key", return_value="dummy"),
            patch.object(le, "fetch_fred_series", side_effect=lambda _s, sid, _k: raw[sid]),
            patch.object(le, "export_csv"),
            patch.object(le, "export_html_dashboard") as mock_html,
            patch("allocation_engine.fetch_move_series", return_value=(pd.Series(dtype="float64"), "Fallback")),
            patch("allocation_engine.fetch_market_prices", side_effect=RuntimeError("Yahoo down")),
            patch("liquidity_engine.pd.Timestamp.now", return_value=walcl_last),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                le.main()
            self.assertIn("Yahoo down", str(ctx.exception))
            mock_html.assert_not_called()


if __name__ == "__main__":
    unittest.main()
