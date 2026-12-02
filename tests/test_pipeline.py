"""Offline tests using synthetic prices (no network). Run: python -m unittest -v"""

import unittest

import numpy as np
import pandas as pd

from stock_predictor import data, evaluation, features, forecast, models


def synthetic_prices(n: int = 1200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2018-01-01", periods=n)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.015, n)))
    open_ = close * (1 + rng.normal(0, 0.003, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.004, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.004, n)))
    volume = rng.integers(1_000_000, 5_000_000, n).astype(float)
    return pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume}, index=dates)


class CleaningTests(unittest.TestCase):
    def test_repairs_dirty_data(self):
        df = synthetic_prices(300)
        df.iloc[10, df.columns.get_loc("Close")] = np.nan
        df.iloc[20, df.columns.get_loc("Close")] = -5
        df = pd.concat([df, df.iloc[[50]]])          # duplicate date
        df = df.sample(frac=1, random_state=1)       # shuffled order
        clean, report = data.clean_data(df)
        self.assertTrue(clean.index.is_monotonic_increasing)
        self.assertTrue(clean.index.is_unique)
        self.assertFalse(clean.isna().any(axis=None))
        self.assertTrue((clean[data.PRICE_COLUMNS] > 0).all(axis=None))
        self.assertEqual(report.duplicates_removed, 1)
        self.assertEqual(report.invalid_prices_fixed, 1)


class FeatureTests(unittest.TestCase):
    def test_rsi_bounds(self):
        rsi = features.compute_rsi(synthetic_prices()["Close"]).dropna()
        self.assertTrue(((rsi >= 0) & (rsi <= 100)).all())

    def test_rsi_only_gains_is_100(self):
        rsi = features.compute_rsi(pd.Series(np.arange(1.0, 50.0)))
        self.assertAlmostEqual(rsi.iloc[-1], 100.0)

    def test_no_lookahead(self):
        """Changing a future price must not change any earlier feature value."""
        prices = synthetic_prices()
        base = features.add_features(prices)
        altered = prices.copy()
        altered.iloc[-1, altered.columns.get_loc("Close")] *= 1.5
        changed = features.add_features(altered)
        cols = features.FEATURE_COLUMNS
        pd.testing.assert_frame_equal(base[cols].iloc[:-1], changed[cols].iloc[:-1])

    def test_split_has_no_overlap(self):
        dataset = features.make_supervised(features.add_features(synthetic_prices()))
        cut = dataset["Target_Date"].iloc[len(dataset) // 2]
        train, test = features.split_by_date(dataset, cut)
        self.assertLess(train["Target_Date"].max(), test["Target_Date"].min())
        self.assertLess(train.index.max(), test["Target_Date"].min())


class PipelineTests(unittest.TestCase):
    def test_end_to_end(self):
        prices = synthetic_prices()
        dataset = features.make_supervised(features.add_features(prices))
        cut = dataset["Target_Date"].iloc[int(len(dataset) * 0.8)]
        train, test = features.split_by_date(dataset, cut)

        preds = {}
        for name, model in models.build_models().items():
            models.fit(model, train)
            preds[name] = models.predict_returns(model, test)
            self.assertGreater(models.walk_forward_cv(model, train, n_splits=3), 0)

        backtest = evaluation.build_backtest_frame(test, preds)
        metrics = evaluation.metrics_table(backtest, list(preds))
        self.assertEqual(len(metrics), 3)
        self.assertTrue(np.isnan(metrics.loc[evaluation.BASELINE_NAME, "Direction Acc %"]))
        self.assertTrue((metrics["RMSE"] > 0).all())

        equity = evaluation.strategy_equity(backtest, list(preds))
        self.assertAlmostEqual(
            equity["Buy & Hold"].iloc[-1], test["Next_Close"].iloc[-1] / test["Close"].iloc[0], places=6
        )

        future = forecast.forecast_future(models.build_models()["Linear Regression"].fit(
            dataset[features.FEATURE_COLUMNS], dataset[features.TARGET]), prices, 10, 0.015)
        self.assertEqual(len(future), 10)
        self.assertTrue((future["Lower_95"] < future["Predicted_Close"]).all())
        self.assertTrue((future["Upper_95"] > future["Predicted_Close"]).all())
        self.assertGreater(future.index[0], prices.index[-1])


if __name__ == "__main__":
    unittest.main()
