"""Unit tests for the G3 Global Liquidity Monitor engine."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

import liquidity_engine as le


def _make_synthetic_raw(n_weeks: int = 120) -> dict[str, pd.Series]:
    dates = pd.date_range("2024-01-03", periods=n_weeks, freq="W-WED")
    t = np.arange(n_weeks, dtype=float)
    return {
        "WALCL": pd.Series(7_000_000.0 + t * 1000.0, index=dates),         # Millions USD
        "WDTGAL": pd.Series(800_000.0, index=dates),                        # Millions USD
        "RRPONTSYD": pd.Series(200.0, index=dates),                         # Billions USD
        "ECBASSETSW": pd.Series(6_000_000.0, index=dates),                  # Millions EUR
        "DEXUSEU": pd.Series(1.10, index=dates),                            # USD per EUR
        "JPNASSETS": pd.Series(6_500_000.0, index=dates),                   # 100M JPY
        "DEXJPUS": pd.Series(150.0, index=dates),                           # JPY per USD
        "BAA10Y": pd.Series(1.5 + 0.3 * np.sin(t / 6.0), index=dates),
        "NFCI": pd.Series(-0.4 + 0.1 * np.cos(t / 6.0), index=dates),
        "DTWEXBGS": pd.Series(115.0 * (1.002 ** t), index=dates),              # Constant % uptrend
        "BAMLH0A3HYC": pd.Series(10.0, index=dates),
        "SOFR": pd.Series(4.5, index=dates),
        "DFF": pd.Series(4.45, index=dates),
    }


class TestLiquidityEngine(unittest.TestCase):
    def test_unit_conversions_and_g3_sum(self) -> None:
        raw = _make_synthetic_raw(n_weeks=90)
        df = le.build_liquidity_dataset(raw, check_freshness=True)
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

    def test_rolling_percentile_rank_ties_nans_invert(self) -> None:
        s = pd.Series([10.0, 20.0, np.nan, 20.0, 30.0])
        pct = le.rolling_percentile_rank(s, window=5, min_periods=3, invert=False)
        inv = le.rolling_percentile_rank(s, window=5, min_periods=3, invert=True)

        self.assertTrue(pd.isna(pct.iloc[0]))
        # At index 3: valid=[10, 20, 20], last=20 -> less=1, eq=2 -> avg_rank=2.5/3 * 100
        self.assertAlmostEqual(pct.iloc[3], (2.5 / 3.0) * 100.0, places=4)
        self.assertAlmostEqual(inv.iloc[3], 100.0 - pct.iloc[3], places=4)
        # At index 4: valid=[10, 20, 20, 30], last=30 -> avg_rank=4.0/4 * 100 = 100.0
        self.assertAlmostEqual(pct.iloc[4], 100.0, places=4)
        self.assertAlmostEqual(inv.iloc[4], 0.0, places=4)

    def test_stress_score_no_silent_drift_when_component_missing(self) -> None:
        raw = _make_synthetic_raw(n_weeks=90)
        # Truncate NFCI to only the last 10 rows -> must NOT average just BAA10Y + USD
        raw["NFCI"] = raw["NFCI"].iloc[-10:]
        df = le.build_liquidity_dataset(raw, check_freshness=False)
        self.assertTrue(df.empty)

    def test_constant_trend_usd_roc_does_not_collapse_stress(self) -> None:
        raw = _make_synthetic_raw(n_weeks=100)
        # Constant USD weekly increment gives nearly flat 26W ROC (not pinned at 0)
        df = le.build_liquidity_dataset(raw, check_freshness=True)
        self.assertGreater(df["stress_score"].mean(), 35.0)
        self.assertLess(df["stress_score"].mean(), 65.0)

    def test_classify_regime_boundaries(self) -> None:
        self.assertEqual(
            le.classify_regime(pd.Series({"stress_score": 10.0, "composite": 70.0})),
            "Stress / Risk-Off",
        )
        self.assertEqual(
            le.classify_regime(pd.Series({"stress_score": 18.0, "composite": 45.0})),
            "Stress / Risk-Off",
        )
        # Stress between 12 and 20 with strong composite (>=50) should NOT whipsaw to Risk-Off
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

    def test_validate_freshness_fails_loudly_on_stale_series(self) -> None:
        raw = _make_synthetic_raw(n_weeks=40)
        raw["BAA10Y"] = raw["BAA10Y"].iloc[:-5]  # 35 days stale (> 14d)
        with self.assertRaises(RuntimeError) as ctx:
            le.validate_freshness(raw)
        self.assertIn("BAA10Y", str(ctx.exception))

        raw_boj = _make_synthetic_raw(n_weeks=40)
        raw_boj["JPNASSETS"] = raw_boj["JPNASSETS"].iloc[:-12]  # 84 days stale (> 65d)
        with self.assertRaises(RuntimeError) as ctx2:
            le.validate_freshness(raw_boj)
        self.assertIn("JPNASSETS", str(ctx2.exception))

    def test_provisional_flag_follows_boj_last_date(self) -> None:
        raw = _make_synthetic_raw(n_weeks=90)
        raw["JPNASSETS"] = raw["JPNASSETS"].iloc[:-3]  # 3 weeks lagging
        df = le.build_liquidity_dataset(raw, check_freshness=True)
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


if __name__ == "__main__":
    unittest.main()
