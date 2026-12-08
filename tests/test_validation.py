import numpy as np
import pandas as pd

from alpha_engine.model import walk_forward_splits
from alpha_engine.backtest import compute_turnover, apply_transaction_costs


def test_walk_forward_purges_forward_label_overlap():
    dates = pd.bdate_range("2018-01-01", periods=900)
    panel = pd.DataFrame({"date": dates, "ticker": "AAA", "fwd_return_1m": 0.01})
    folds = list(walk_forward_splits(panel, train_years=2, test_months=1, label_horizon_days=21))
    assert folds
    train, test = folds[0]
    assert (train.date.max() < test.date.min())
    gap = (test.date.min() - train.date.max()).days
    assert gap >= 21


def test_turnover_is_half_gross_weight_change():
    weights = pd.DataFrame([
        {"date": "2024-01-31", "ticker": "A", "weight": 0.5},
        {"date": "2024-01-31", "ticker": "B", "weight": -0.5},
        {"date": "2024-02-29", "ticker": "A", "weight": 0.0},
        {"date": "2024-02-29", "ticker": "B", "weight": 0.0},
    ])
    turnover = compute_turnover(weights)
    assert np.isclose(turnover.iloc[0], 0.5)
    assert np.isclose(turnover.iloc[1], 0.5)


def test_transaction_cost_is_deducted_from_return():
    gross = pd.Series([0.02])
    turnover = pd.Series([1.0])
    net = apply_transaction_costs(gross, turnover, cost_bps=10)
    assert np.isclose(net.iloc[0], 0.019)
