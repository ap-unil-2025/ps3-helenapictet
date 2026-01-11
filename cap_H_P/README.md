# Airbnb Price Prediction (Geneva) — with Review Sentiment

This project predicts **nightly Airbnb listing prices in Geneva** using a reproducible machine-learning pipeline.  
It compares **baseline models (structured listing data only)** vs. **sentiment-enhanced models** using review text aggregated into listing-level sentiment features.

**Models used**
- Random Forest Regressor
- Gradient Boosting Regressor

**Main question**
> Do review sentiment features improve machine-learning predictions of Airbnb prices in Geneva?

---

## Project Structure

cap_H_P/
├─ data/
│ ├─ raw/
│ │ ├─ listings.csv
│ │ ├─ neighbourhoods.csv (not used but good for exploration)
│ │ └─ reviews.csv
│ └─ processed/
├─ src/
│ ├─ review_1_2.py
│ ├─ data_prep_sent_1_2.py
│ ├─ train_model_1_2.py
│ ├─ sentiment_1_2.py
│ ├─ visu_1_2.py
│ ├─ amenities.py
│ └─ explore_data.py
├─ models/
├─ results/
├─ environment.yml
├─ explore.py
├─ main.py
└─ README.md

## Quickstart

1) Create the environment  
```bash
conda env create -f environment.yml
conda activate airbnb-price-pred


## 2) Pipeline overview (what each script does + what it produces)

Add:

```md
## Pipeline Overview

The pipeline runs these steps in order:

1. **src/review_1_2.py**  
   - Cleans and aggregates review data
   - Produces listing-level sentiment-ready review aggregates

2. **src/data_prep_sent_1_2.py**  
   - Cleans listings (price parsing, missing values, outliers)
   - Feature engineering (amenities, geospatial distances, host activity)
   - Exports processed modeling dataset

3. **src/train_model_1_2.py**  
   - Trains baseline models (no sentiment)
   - Saves baseline model artifacts

4. **src/sentiment_1_2.py**  
   - Computes TextBlob sentiment features from review text
   - Merges sentiment features into listings
   - Trains sentiment-enhanced models + comparison table

5. **src/visu_1_2.py**  
   - Generates plots and summary dashboard in `results/`

## Outputs

### `data/processed/`
- Processed datasets (cleaned listings, engineered features, sentiment aggregates)

### `models/`
Saved artifacts for inference:
- `price_model_baseline.pkl`
- `price_model_with_sentiment.pkl`
- `label_encoders.pkl`
- `feature_columns.pkl`

### `results/`
Model evaluation + visualizations:
- `sentiment_model_comparison.csv`
- `model_comparison.png`
- `feature_importance.png`
- `sentiment_distribution.png`
- `sentiment_features_selected.png`
- (optional dashboards: `metrics_table.png`, `summary_dashboard.png`)

## Results (Test Set)

- **Best baseline:** Random Forest (MAE ≈ 25.59, R² ≈ 0.4298)  
- **Best overall:** Gradient Boosting + sentiment (MAE ≈ 25.28, R² ≈ 0.4431)

Sentiment provides a **modest but consistent** improvement in this dataset.


## Reproducibility Notes

- Train/test split: 80/20 with `random_state=42`
- Models: Random Forest + Gradient Boosting
- Metrics: MAE and R²

### Known limitation (important)
Label encoding and feature selection are currently applied **before** the train/test split, which may introduce mild information leakage and slightly optimistic test metrics. This is discussed in the report and can be fixed by refactoring into a scikit-learn `Pipeline`.
