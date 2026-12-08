"""
alpha_engine
============

An end-to-end quantitative equity strategy: engineers alpha factors from
price data, trains a LightGBM LambdaRank model to predict cross-sectional
stock returns, constructs a dollar-neutral long-short portfolio, and
evaluates performance using industry-standard metrics.

Pipeline:
    database.py  -> SQLite schema + data ingestion
    features.py  -> cross-sectional alpha factor engineering
    model.py     -> LightGBM LambdaRank training (walk-forward validation)
    backtest.py  -> dollar-neutral long-short portfolio simulation
    report.py    -> performance tearsheet
"""

from .database import DB_PATH, UNIVERSE, initialize_db, ingest_prices, ingest_fundamentals
from .features import build_feature_matrix
from .model import train_walk_forward, information_coefficient, icir
from .backtest import construct_portfolio, simulate_pnl
from .report import compute_all_metrics, print_tearsheet, plot_tearsheet

__version__ = "0.1.0"

__all__ = [
    "DB_PATH",
    "UNIVERSE",
    "initialize_db",
    "ingest_prices",
    "ingest_fundamentals",
    "build_feature_matrix",
    "train_walk_forward",
    "information_coefficient",
    "icir",
    "construct_portfolio",
    "simulate_pnl",
    "compute_all_metrics",
    "print_tearsheet",
    "plot_tearsheet",
]
