import unittest

from predictor import backtest_mae, linear_regression_coefficients, mean_absolute_error, predict_next_price


class PredictorTests(unittest.TestCase):
    def test_linear_regression_coefficients(self):
        slope, intercept = linear_regression_coefficients([(0, 2), (1, 4), (2, 6), (3, 8)])
        self.assertAlmostEqual(slope, 2.0, places=6)
        self.assertAlmostEqual(intercept, 2.0, places=6)

    def test_predict_next_price(self):
        prices = [10, 12, 14, 16, 18]
        pred = predict_next_price(prices)
        self.assertAlmostEqual(pred, 20.0, places=6)

    def test_mean_absolute_error(self):
        mae = mean_absolute_error([10, 20, 30], [12, 19, 33])
        self.assertAlmostEqual(mae, 2.0, places=6)

    def test_backtest_mae_runs(self):
        prices = [100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111]
        mae = backtest_mae(prices)
        self.assertGreaterEqual(mae, 0.0)


if __name__ == "__main__":
    unittest.main()
