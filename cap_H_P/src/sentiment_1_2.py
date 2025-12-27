"""
Sentiment-Enhanced Price Prediction Model Comparison
"""

import os
import sys
import inspect
import pandas as pd
from textblob import TextBlob

# -------------------------------------------------------------------
# Paths & imports
# -------------------------------------------------------------------
PROJECT_ROOT = "/files/cap_H_P"
PROJECT_SRC = os.path.join(PROJECT_ROOT, "src")

if PROJECT_SRC not in sys.path:
    sys.path.insert(0, PROJECT_SRC)

from train_model_1_2 import (
    prepare_data,
    train_random_forest,
    train_gradient_boosting,
    compare_models,
    save_model,
)

from feature_engineering import engineer_all_features

# -------------------------------------------------------------------
# File paths
# -------------------------------------------------------------------
LISTINGS_PATH = os.path.join(PROJECT_ROOT, "data/processed/listings_final_with_features.csv")
REVIEWS_PATH = os.path.join(PROJECT_ROOT, "data/raw/reviews.csv")

SENTIMENT_OUT = os.path.join(PROJECT_ROOT, "data/processed/sentiment_features.csv")
RESULTS_OUT = os.path.join(PROJECT_ROOT, "results/sentiment_model_comparison.csv")

os.makedirs(os.path.dirname(RESULTS_OUT), exist_ok=True)


# -------------------------------------------------------------------
# prepare_data compatibility wrapper
# -------------------------------------------------------------------
def prepare_data_compat(df: pd.DataFrame, **kwargs):
    """
    Always returns 6 values:
        (X_train, X_test, y_train, y_test, enc, feats)
    """
    if "price" not in df.columns:
        raise KeyError("prepare_data_compat expects target column 'price' in df")

    out = prepare_data(df, **kwargs)

    if not isinstance(out, tuple):
        raise ValueError(f"prepare_data returned {type(out)} (expected tuple)")

    if len(out) == 6:
        return out

    if len(out) == 4:
        X_train, X_test, y_train, y_test = out
        enc = None
        feats = list(X_train.columns) if hasattr(X_train, "columns") else []
        return X_train, X_test, y_train, y_test, enc, feats

    if len(out) == 3:
        X_train, X_test, _ = out
        # rebuild y using indices
        y_train = df.loc[X_train.index, "price"]
        y_test = df.loc[X_test.index, "price"]
        enc = None
        feats = list(X_train.columns) if hasattr(X_train, "columns") else []
        return X_train, X_test, y_train, y_test, enc, feats

    raise ValueError(f"prepare_data returned {len(out)} values (expected 3, 4, or 6)")


# -------------------------------------------------------------------
# Training function compatibility wrappers
# -------------------------------------------------------------------
def _n_params(fn):
    return len([
        p for p in inspect.signature(fn).parameters.values()
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    ])

def train_rf_compat(X_train, X_test, y_train, y_test):
    """
    Supports:
      - train_random_forest(X_train, X_test, y_train, y_test)
      - train_random_forest(X_train, y_train)
    """
    n = _n_params(train_random_forest)
    if n >= 4:
        return train_random_forest(X_train, X_test, y_train, y_test)
    elif n == 2:
        return train_random_forest(X_train, y_train)
    else:
        raise TypeError(f"Unexpected signature for train_random_forest: expects {n} args")

def train_gb_compat(X_train, X_test, y_train, y_test):
    """
    Supports:
      - train_gradient_boosting(X_train, X_test, y_train, y_test)
      - train_gradient_boosting(X_train, y_train)
    """
    n = _n_params(train_gradient_boosting)
    if n >= 4:
        return train_gradient_boosting(X_train, X_test, y_train, y_test)
    elif n == 2:
        return train_gradient_boosting(X_train, y_train)
    else:
        raise TypeError(f"Unexpected signature for train_gradient_boosting: expects {n} args")


# -------------------------------------------------------------------
# Sentiment feature creation
# -------------------------------------------------------------------
def calculate_sentiment_textblob(text):
    if pd.isna(text) or text == "":
        return 0.0, 0.0
    try:
        blob = TextBlob(str(text))
        return blob.sentiment.polarity, blob.sentiment.subjectivity
    except Exception:
        return 0.0, 0.0


def build_sentiment_features(reviews_df: pd.DataFrame) -> pd.DataFrame:
    print("\n" + "=" * 60)
    print("CALCULATING & AGGREGATING SENTIMENT")
    print("=" * 60)

    sentiments = reviews_df["comments"].apply(calculate_sentiment_textblob)
    reviews_df["sentiment_polarity"] = sentiments.apply(lambda x: x[0])
    reviews_df["sentiment_subjectivity"] = sentiments.apply(lambda x: x[1])

    agg = reviews_df.groupby("listing_id").agg(
        sentiment_mean=("sentiment_polarity", "mean"),
        sentiment_std=("sentiment_polarity", "std"),
        sentiment_min=("sentiment_polarity", "min"),
        sentiment_max=("sentiment_polarity", "max"),
        sentiment_subjectivity_mean=("sentiment_subjectivity", "mean"),
        review_count_sentiment=("comments", "count"),
    ).reset_index()

    agg["sentiment_std"] = agg["sentiment_std"].fillna(0.0)
    agg["sentiment_range"] = agg["sentiment_max"] - agg["sentiment_min"]

    return agg


def merge_sentiment_features(listings_df: pd.DataFrame, sentiment_df: pd.DataFrame):
    print("\n" + "=" * 60)
    print("MERGING SENTIMENT WITH LISTINGS")
    print("=" * 60)

    if "id" not in listings_df.columns:
        raise KeyError("Expected 'id' column in listings dataset.")

    listings_df = listings_df.copy()
    sentiment_df = sentiment_df.copy()

    listings_df["id"] = listings_df["id"].astype(str)
    sentiment_df["listing_id"] = sentiment_df["listing_id"].astype(str)

    merged = listings_df.merge(
        sentiment_df, left_on="id", right_on="listing_id", how="left"
    ).drop(columns=["listing_id"])

    sentiment_cols = [c for c in sentiment_df.columns if c != "listing_id"]
    for col in sentiment_cols:
        merged[col] = merged[col].fillna(0.0)

    return merged, sentiment_cols


# -------------------------------------------------------------------
# Main pipeline
# -------------------------------------------------------------------
def train_and_compare():
    print("\n" + "=" * 60)
    print("AIRBNB PRICE PREDICTION: BASELINE vs SENTIMENT-ENHANCED")
    print("=" * 60)

    print("\nLoading listings data...")
    listings_df = pd.read_csv(LISTINGS_PATH)
    print(f"✓ Loaded {len(listings_df)} listings")

    print("\nRunning feature engineering...")
    listings_df = engineer_all_features(listings_df, include_advanced=False)

    # ---------------- BASELINE ----------------
    print("\n" + "=" * 60)
    print("TRAINING BASELINE MODEL (NO SENTIMENT)")
    print("=" * 60)

    base_df = listings_df.drop(columns=["id"], errors="ignore")

    X_train_base, X_test_base, y_train_base, y_test_base, enc_base, feats_base = prepare_data_compat(
        base_df, use_feature_selection=True, target_features=45
    )

    rf_base = train_rf_compat(X_train_base, X_test_base, y_train_base, y_test_base)
    gb_base = train_gb_compat(X_train_base, X_test_base, y_train_base, y_test_base)

    winner_base, best_model_base = compare_models(rf_base, gb_base)

    # Metric extraction (works if dict-based like before)
    def _get_metric(obj, key):
        if isinstance(obj, dict) and key in obj:
            return obj[key]
        return None

    base_mae = _get_metric(gb_base, "test_mae") if winner_base == "gb" else _get_metric(rf_base, "test_mae")
    base_r2 = _get_metric(gb_base, "test_r2") if winner_base == "gb" else _get_metric(rf_base, "test_r2")

    # ---------------- SENTIMENT ----------------
    print("\n" + "=" * 60)
    print("TRAINING SENTIMENT-ENHANCED MODEL")
    print("=" * 60)

    reviews_df = pd.read_csv(REVIEWS_PATH)
    sentiment_df = build_sentiment_features(reviews_df)
    sentiment_df.to_csv(SENTIMENT_OUT, index=False)
    print(f"✓ Sentiment features saved to: {SENTIMENT_OUT}")

    sent_merged, sent_cols = merge_sentiment_features(listings_df, sentiment_df)
    sent_df = sent_merged.drop(columns=["id"], errors="ignore")

    X_train_sent, X_test_sent, y_train_sent, y_test_sent, enc_sent, feats_sent = prepare_data_compat(
        sent_df, use_feature_selection=True, target_features=45
    )

    rf_sent = train_rf_compat(X_train_sent, X_test_sent, y_train_sent, y_test_sent)
    gb_sent = train_gb_compat(X_train_sent, X_test_sent, y_train_sent, y_test_sent)

    winner_sent, best_model_sent = compare_models(rf_sent, gb_sent)

    sent_mae = _get_metric(gb_sent, "test_mae") if winner_sent == "gb" else _get_metric(rf_sent, "test_mae")
    sent_r2 = _get_metric(gb_sent, "test_r2") if winner_sent == "gb" else _get_metric(rf_sent, "test_r2")

    sentiment_features_selected = [f for f in feats_sent if f in sent_cols]

    # ---------------- Save results ----------------
    results = pd.DataFrame({
        "model": ["baseline", "sentiment"],
        "winning_algorithm": [winner_base, winner_sent],
        "test_mae": [base_mae, sent_mae],
        "test_r2": [base_r2, sent_r2],
        "num_features": [len(feats_base), len(feats_sent)],
        "num_sentiment_features": [0, len(sentiment_features_selected)],
    })
    results.to_csv(RESULTS_OUT, index=False)
    print(f"\n✓ Results saved to: {RESULTS_OUT}")

    # Save models (if your save_model expects these args, this will work)
    try:
        save_model(best_model_sent, enc_sent, feats_sent, model_name="price_model_with_sentiment")
        print("✓ Sentiment-enhanced model saved")
    except TypeError:
        save_model(best_model_sent, model_name="price_model_with_sentiment")
        print("✓ Sentiment-enhanced model saved (simple signature)")

    try:
        save_model(best_model_base, enc_base, feats_base, model_name="price_model_baseline")
        print("✓ Baseline model saved")
    except TypeError:
        save_model(best_model_base, model_name="price_model_baseline")
        print("✓ Baseline model saved (simple signature)")

    print("\n✅ DONE")


if __name__ == "__main__":
    train_and_compare()


