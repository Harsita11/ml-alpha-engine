# model.py
# Trains a LightGBM Learning-to-Rank model to predict cross-sectional
# stock return rankings. Uses walk-forward (expanding window) validation
# to strictly eliminate lookahead bias.

import logging
import os
from typing import Iterator, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd

from .database import get_connection, DB_PATH
from .features import build_feature_matrix

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

MODEL_DIR  = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

FEATURE_COLS = [
    "mom_1m", "mom_3m", "mom_6m", "mom_12m",
    "reversal_1m", "vol_realized", "vol_ratio",
    "rsi_14", "amihud_illiq", "price_to_ma50",
    "price_to_ma200", "vol_trend",
]
TARGET_COL = "fwd_return_1m"

# ── 1. Label Encoding ─────────────────────────────────────────────────────────

def encode_labels(panel: pd.DataFrame) -> pd.DataFrame:
    """
    Convert continuous forward returns → integer quintile ranks (0–4)
    within each cross-section (date).

    LightGBM ranker needs non-negative integer labels where higher = better.
    Quintile 4 = top 20% stocks (longs), Quintile 0 = bottom 20% (shorts).
    """
    panel = panel.copy()
    panel["label"] = (
        panel.groupby("date")[TARGET_COL]
             .transform(lambda x: pd.qcut(x, q=5, labels=False, duplicates="drop"))
    )
    return panel.dropna(subset=["label"])


# ── 2. Walk-Forward Split ─────────────────────────────────────────────────────

def walk_forward_splits(
    panel: pd.DataFrame,
    train_years: int = 2,
    test_months: int = 6,
    label_horizon_days: int = 21,
) -> Iterator[Tuple[pd.DataFrame, pd.DataFrame]]:
    """Yield expanding-window train/test folds with a label-overlap purge.

    A row dated t has a forward-return label ending at t + horizon. Therefore
    the final `label_horizon_days` observations before each test window are
    excluded from training. This prevents training labels from consuming
    prices that belong to the nominal test period.
    """
    dates = np.array(sorted(pd.to_datetime(panel["date"]).unique()))
    train_days = train_years * 252
    test_days = test_months * 21
    start = train_days

    while start + test_days <= len(dates):
        test_dates = dates[start : start + test_days]
        train_end = max(0, start - label_horizon_days)
        train_dates = dates[:train_end]
        if len(train_dates) and len(test_dates):
            train_df = panel[pd.to_datetime(panel["date"]).isin(train_dates)].copy()
            test_df = panel[pd.to_datetime(panel["date"]).isin(test_dates)].copy()
            yield train_df, test_df
        start += test_days


# ── 3. LightGBM Dataset Builder ───────────────────────────────────────────────

def make_lgb_dataset(df: pd.DataFrame) -> lgb.Dataset:
    """
    Build a LightGBM Dataset with group structure.
    Groups = number of stocks per date (required for LambdaRank).
    """
    X      = df[FEATURE_COLS].values
    y      = df["label"].astype(int).values
    groups = df.groupby("date").size().values   # stocks per rebalance date

    return lgb.Dataset(X, label=y, group=groups, feature_name=FEATURE_COLS)


# ── 4. Hyperparameters ────────────────────────────────────────────────────────

LGB_PARAMS = {
    "objective":        "lambdarank",   # Learning-to-Rank
    "metric":           "ndcg",         # Normalized Discounted Cumulative Gain
    "ndcg_eval_at":     [5, 10],        # Evaluate NDCG@5 and NDCG@10
    "learning_rate":    0.03,
    "num_leaves":       31,
    "max_depth":        5,
    "min_data_in_leaf": 20,
    "feature_fraction": 0.8,            # column subsampling
    "bagging_fraction": 0.8,
    "bagging_freq":     5,
    "lambda_l1":        0.1,
    "lambda_l2":        0.1,
    "verbose":          -1,
    "n_jobs":           -1,
}


# ── 5. Train Single Fold ──────────────────────────────────────────────────────

def train_fold(
    train_df: pd.DataFrame,
    val_df:   pd.DataFrame,
    params:   dict = LGB_PARAMS,
    num_rounds: int = 500,
) -> lgb.Booster:
    """Train one fold with early stopping on validation NDCG@10."""
    dtrain = make_lgb_dataset(train_df)
    dval   = make_lgb_dataset(val_df)

    callbacks: list = [
        lgb.early_stopping(stopping_rounds=50, verbose=False),
        lgb.log_evaluation(period=100),
    ]

    model = lgb.train(
        params,
        dtrain,
        num_boost_round    = num_rounds,
        valid_sets         = [dval],
        valid_names        = ["val"],
        callbacks          = callbacks,
    )
    return model


# ── 6. Information Coefficient ────────────────────────────────────────────────

def information_coefficient(
    y_pred: np.ndarray,
    y_true: np.ndarray,
) -> float:
    """
    IC = Spearman rank correlation between predicted scores and actual returns.
    IC > 0.05 is considered a meaningful signal at most quant funds.
    """
    from scipy.stats import spearmanr
    ic, _ = spearmanr(y_pred, y_true)
    return ic


def icir(ics: list[float]) -> float:
    """IC Information Ratio = mean(IC) / std(IC). Measures signal consistency."""
    arr = np.array(ics)
    return arr.mean() / (arr.std() + 1e-8)


# ── 7. Full Walk-Forward Training Loop ───────────────────────────────────────

def train_walk_forward(
    panel: pd.DataFrame,
    train_years: int = 2,
    test_months: int = 6,
    validation_months: int = 3,
    label_horizon_days: int = 21,
) -> dict:
    """Train expanding-window models with separate train/validation/test data.

    The validation tail is used only for early stopping. A purge gap equal to
    the forward-label horizon separates core training from validation, and
    `walk_forward_splits` applies another purge before the untouched test set.
    """
    panel = encode_labels(panel)
    panel["date"] = pd.to_datetime(panel["date"])
    panel = panel.sort_values(["date", "ticker"]).reset_index(drop=True)

    fold_ics, fold_models, all_preds = [], [], []
    splits = list(walk_forward_splits(
        panel, train_years, test_months, label_horizon_days
    ))
    logger.info("Running %s purged walk-forward folds...", len(splits))

    for fold_idx, (development_df, test_df) in enumerate(splits):
        development_dates = np.array(sorted(development_df["date"].unique()))
        validation_days = validation_months * 21
        if len(development_dates) <= validation_days + label_horizon_days:
            logger.warning("Skipping fold %s: insufficient development history", fold_idx + 1)
            continue

        val_start = len(development_dates) - validation_days
        core_end = val_start - label_horizon_days
        core_dates = development_dates[:core_end]
        val_dates = development_dates[val_start:]
        train_df = development_df[development_df["date"].isin(core_dates)].copy()
        val_df = development_df[development_df["date"].isin(val_dates)].copy()
        if train_df.empty or val_df.empty or test_df.empty:
            continue

        logger.info(
            "Fold %s/%s | train=%s rows | validation=%s rows | test=%s rows",
            fold_idx + 1, len(splits), len(train_df), len(val_df), len(test_df)
        )
        model = train_fold(train_df, val_df)
        test_df = test_df.copy()
        test_df["predicted_score"] = model.predict(test_df[FEATURE_COLS].values)

        date_ics = test_df.groupby("date").apply(
            lambda g: information_coefficient(
                g["predicted_score"].to_numpy(), g[TARGET_COL].to_numpy()
            )
        ).dropna()
        mean_ic = float(date_ics.mean()) if not date_ics.empty else float("nan")
        fold_ics.append(mean_ic)
        fold_models.append(model)
        all_preds.append(test_df)
        logger.info("  Untouched test-fold IC = %.4f", mean_ic)

        model.save_model(os.path.join(MODEL_DIR, f"model_fold_{fold_idx + 1}.lgb"))

    if not all_preds:
        raise ValueError(
            "No walk-forward folds were produced. Reduce train_years/validation_months "
            "or provide a longer history."
        )

    results = {
        "fold_ics": fold_ics,
        "mean_ic": float(np.nanmean(fold_ics)),
        "icir": icir([x for x in fold_ics if np.isfinite(x)]),
        "models": fold_models,
        "predictions": pd.concat(all_preds, ignore_index=True),
    }
    logger.info("\n%s\nMean out-of-sample IC: %.4f\nICIR: %.4f\n%s",
                "=" * 40, results["mean_ic"], results["icir"], "=" * 40)
    return results


# ── 8. Feature Importance ─────────────────────────────────────────────────────

def feature_importance(models: list[lgb.Booster]) -> pd.DataFrame:
    """
    Average feature importance across all folds.
    Useful for understanding which factors drive alpha.
    """
    imp_dfs = []
    for model in models:
        imp = pd.DataFrame({
            "feature":    model.feature_name(),
            "importance": model.feature_importance(importance_type="gain"),
        })
        imp_dfs.append(imp)

    avg_imp = (
        pd.concat(imp_dfs)
          .groupby("feature")["importance"]
          .mean()
          .sort_values(ascending=False)
          .reset_index()
    )
    return avg_imp


# ── 9. Persist Predictions to SQL ────────────────────────────────────────────

def save_predictions(predictions: pd.DataFrame, db_path: str = DB_PATH):
    """Store out-of-sample predictions in the `predictions` table."""
    df = predictions[["ticker", "date", "predicted_score", TARGET_COL]].copy()
    df = df.rename(columns={
        "predicted_score": "predicted_rank",
        TARGET_COL:        "actual_return",
    })
    df["date"] = df["date"].astype(str)

    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM predictions")
        df.to_sql("predictions", conn, if_exists="append", index=False)

    logger.info(f"Saved {len(df):,} prediction rows to DB")


# ── 10. Entry Point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    logger.info("Building feature matrix...")
    panel = build_feature_matrix()

    logger.info("Starting walk-forward training...")
    results = train_walk_forward(panel, train_years=2, test_months=6)

    imp = feature_importance(results["models"])
    print("\nTop features by gain:")
    print(imp.to_string(index=False))

    save_predictions(results["predictions"])
    print("\n✅ Model training complete.")