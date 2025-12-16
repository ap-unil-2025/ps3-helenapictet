import pandas as pd
import numpy as np
from textblob import TextBlob

import os
import sys
import pandas as pd
import numpy as np
from textblob import TextBlob

# --- make sure the project src folder is on the path ---
PROJECT_SRC = "/files/capstone_Helena_Pictet/src"
if PROJECT_SRC not in sys.path:
    sys.path.insert(0, PROJECT_SRC)

# now these modules can be found
from feature_engineering import engineer_all_features
from train_model import (
    prepare_data,
    train_random_forest,
    train_gradient_boosting,
    compare_models,
    save_model,
)

REVIEWS_PATH = "/files/capstone_Helena_Pictet/data/raw/reviews.csv"
LISTINGS_PATH = "/files/capstone_Helena_Pictet/data/processed/listings_features.csv"
SENTIMENT_OUT = "/files/capstone_Helena_Pictet/data/processed/sentiment_features.csv"


# ============================================================
# STEP 1: Load and Explore Reviews Data
# ============================================================

def load_and_explore_reviews():
    reviews_df = pd.read_csv(REVIEWS_PATH)

    print(f"\n✓ Loaded {len(reviews_df)} reviews")
    print(f"✓ Columns: {list(reviews_df.columns)}")
    print("\n📊 Data Sample:")
    print(reviews_df.head(3))

    print("\n📈 Reviews per listing:")
    reviews_per_listing = reviews_df.groupby("listing_id").size()
    print(f"  Mean:   {reviews_per_listing.mean():.1f}")
    print(f"  Median: {reviews_per_listing.median():.1f}")
    print(f"  Max:    {reviews_per_listing.max()}")

    return reviews_df


# ============================================================
# STEP 2: Calculate Sentiment Scores
# ============================================================

def calculate_sentiment_textblob(text):
    """
    Calculate sentiment using TextBlob.
    Returns (polarity, subjectivity).
    """
    if pd.isna(text) or text == "":
        return 0.0, 0.0

    try:
        blob = TextBlob(str(text))
        return blob.sentiment.polarity, blob.sentiment.subjectivity
    except Exception:
        return 0.0, 0.0


def add_sentiment_features(reviews_df):
    print("\n" + "=" * 60)
    print("CALCULATING SENTIMENT SCORES")
    print("=" * 60)

    print("\nAnalyzing sentiment for all reviews...")

    sentiments = reviews_df["comments"].apply(calculate_sentiment_textblob)
    reviews_df["sentiment_polarity"] = sentiments.apply(lambda x: x[0])
    reviews_df["sentiment_subjectivity"] = sentiments.apply(lambda x: x[1])

    reviews_df["sentiment_category"] = pd.cut(
        reviews_df["sentiment_polarity"],
        bins=[-1, -0.1, 0.1, 1],
        labels=["negative", "neutral", "positive"],
    )

    print(f"\n✓ Sentiment calculated for {len(reviews_df)} reviews")

    print("\n📊 Sentiment Distribution:")
    print(reviews_df["sentiment_category"].value_counts())

    print("\n📈 Sentiment Statistics:")
    print(reviews_df["sentiment_polarity"].describe())

    return reviews_df


# ============================================================
# STEP 3: Aggregate Sentiment by Listing
# ============================================================

def aggregate_sentiment_by_listing(reviews_df):
    print("\n" + "=" * 60)
    print("AGGREGATING SENTIMENT BY LISTING")
    print("=" * 60)

    sentiment_features = reviews_df.groupby("listing_id").agg(
        {
            "sentiment_polarity": ["mean", "std", "min", "max"],
            "sentiment_subjectivity": "mean",
            "comments": "count",
        }
    ).reset_index()

    sentiment_features.columns = [
        "listing_id",
        "sentiment_mean",
        "sentiment_std",
        "sentiment_min",
        "sentiment_max",
        "sentiment_subjectivity_mean",
        "review_count_sentiment",
    ]

    sentiment_features["sentiment_std"] = sentiment_features["sentiment_std"].fillna(0.0)
    sentiment_features["sentiment_range"] = (
        sentiment_features["sentiment_max"] - sentiment_features["sentiment_min"]
    )

    # Positive / negative ratios
    review_categories = (
        reviews_df.groupby("listing_id")["sentiment_category"]
        .value_counts()
        .unstack(fill_value=0)
    )

    if "positive" in review_categories.columns:
        sentiment_features["positive_review_ratio"] = (
            review_categories["positive"] / review_categories.sum(axis=1)
        ).values
    else:
        sentiment_features["positive_review_ratio"] = 0.0

    if "negative" in review_categories.columns:
        sentiment_features["negative_review_ratio"] = (
            review_categories["negative"] / review_categories.sum(axis=1)
        ).values
    else:
        sentiment_features["negative_review_ratio"] = 0.0

    print(f"\n✓ Created sentiment features for {len(sentiment_features)} listings")
    print("\n📊 Sentiment Features (head):")
    print(sentiment_features.head())

    return sentiment_features


# ============================================================
# STEP 4: Merge sentiment with listings (engineered)
# ============================================================

def merge_sentiment_with_listings(listings_df, sentiment_features):
    """
    Merge sentiment features into the (already feature-engineered) listings_df.
    """
    print("\n" + "=" * 60)
    print("MERGING SENTIMENT WITH LISTINGS")
    print("=" * 60)

    listings_df = listings_df.copy()
    sentiment_features = sentiment_features.copy()

    listings_df["id"] = listings_df["id"].astype(str)
    sentiment_features["listing_id"] = sentiment_features["listing_id"].astype(str)

    merged = listings_df.merge(
        sentiment_features, left_on="id", right_on="listing_id", how="left"
    )

    # Drop duplicate key
    if "listing_id" in merged.columns:
        merged = merged.drop(columns=["listing_id"])

    # Fill missing sentiment (listings with no reviews)
    sentiment_cols = [
        c for c in sentiment_features.columns if c != "listing_id"
    ]
    for col in sentiment_cols:
        if col in merged.columns:
            merged[col] = merged[col].fillna(0.0)

    print(f"✓ Total listings after merge: {len(merged)}")
    print(f"✓ Sentiment columns added: {len(sentiment_cols)}")

    return merged, sentiment_cols


# ============================================================
# STEP 5: Full pipeline – train baseline vs sentiment-enhanced
# ============================================================

def run_sentiment_training_comparison():
    """
    1. Build sentiment features from reviews
    2. Train BASE model (no sentiment)
    3. Train ENHANCED model (with sentiment)
    4. Compare metrics and save enhanced model
    """
    print("\n" + "=" * 60)
    print("SENTIMENT-ENHANCED PRICE MODEL PIPELINE")
    print("=" * 60)

    # ----- Sentiment part -----
    reviews_df = load_and_explore_reviews()
    reviews_df = add_sentiment_features(reviews_df)
    sentiment_features = aggregate_sentiment_by_listing(reviews_df)

    sentiment_features.to_csv(SENTIMENT_OUT, index=False)
    print(f"\n✓ Sentiment features saved to: {SENTIMENT_OUT}")

    # ----- Load listings & feature engineering (same as your main model) -----
    print("\nLoading listings data...")
    base_df = pd.read_csv(LISTINGS_PATH)
    print(f"✓ Loaded {len(base_df)} rows, {len(base_df.columns)} columns")

    print("\nRunning feature engineering (same as main model)...")
    fe_df = engineer_all_features(base_df.copy(), include_advanced=False)

    # ========================= BASELINE MODEL =========================
    print("\n" + "=" * 60)
    print("BASELINE MODEL (NO SENTIMENT FEATURES)")
    print("=" * 60)

    X_base, y_base, encoders_base = prepare_data(
        fe_df.copy(), use_feature_selection=True, target_features=45
    )

    rf_base = train_random_forest(X_base, y_base)
    gb_base = train_gradient_boosting(X_base, y_base)
    winner_base, best_model_base = compare_models(rf_base, gb_base)

    base_best_mae = (
        gb_base["test_mae"] if winner_base == "gb" else rf_base["test_mae"]
    )
    base_best_r2 = (
        gb_base["test_r2"] if winner_base == "gb" else rf_base["test_r2"]
    )

    # ===================== SENTIMENT-ENHANCED MODEL ===================
    print("\n" + "=" * 60)
    print("ENHANCED MODEL (WITH SENTIMENT FEATURES)")
    print("=" * 60)

    fe_sent_df, sentiment_cols = merge_sentiment_with_listings(
        fe_df.copy(), sentiment_features
    )

    X_enh, y_enh, encoders_enh = prepare_data(
        fe_sent_df.copy(), use_feature_selection=True, target_features=45
    )

    rf_enh = train_random_forest(X_enh, y_enh)
    gb_enh = train_gradient_boosting(X_enh, y_enh)
    winner_enh, best_model_enh = compare_models(rf_enh, gb_enh)

    enh_best_mae = (
        gb_enh["test_mae"] if winner_enh == "gb" else rf_enh["test_mae"]
    )
    enh_best_r2 = (
        gb_enh["test_r2"] if winner_enh == "gb" else rf_enh["test_r2"]
    )

    # ======================= FINAL COMPARISON ========================
    print("\n" + "=" * 60)
    print("📊 BASELINE vs SENTIMENT-ENHANCED (BEST MODELS)")
    print("=" * 60)

    mae_diff = base_best_mae - enh_best_mae
    r2_diff = enh_best_r2 - base_best_r2

    print(f"\nBest Baseline MAE:   ${base_best_mae:.2f}")
    print(f"Best Enhanced MAE:   ${enh_best_mae:.2f}")
    print(f"MAE Improvement:     ${mae_diff:.2f}")

    print(f"\nBest Baseline R²:    {base_best_r2:.4f}")
    print(f"Best Enhanced R²:    {enh_best_r2:.4f}")
    print(f"R² Improvement:      {r2_diff:.4f}")

    if mae_diff > 0:
        print("\n✅ Sentiment features improved the model!")
    else:
        print("\n⚠️ Sentiment features did *not* improve MAE (at least with current setup).")

    # Optionally save the enhanced model separately
    print("\nSaving enhanced model with sentiment features...")
    save_model(
        best_model_enh,
        encoders_enh,
        X_enh.columns.tolist(),
        model_name="price_model_with_sentiment",
    )

    print("\n" + "=" * 60)
    print("✅ SENTIMENT PIPELINE COMPLETE")
    print("=" * 60)


# ============================================================
# Run when called as script
# ============================================================

if __name__ == "__main__":
    run_sentiment_training_comparison()
