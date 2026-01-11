import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.feature_selection import SelectKBest, f_regression, mutual_info_regression

# Import our feature engineering module
from review_1_2 import engineer_all_features

# Create models directory
os.makedirs('/files/cap_H_P/models', exist_ok=True)


def select_best_features(X, y, feature_names, target_k=35):
    """
    Select the best K features using multiple methods and consensus
    """
    print("\n" + "="*60)
    print("INTELLIGENT FEATURE SELECTION")
    print("="*60)
    print(f"Starting features: {len(feature_names)}")
    print(f"Target features: {target_k}")
    
    # Method 1: F-statistic
    print("\n1️  Running F-statistic selection...")
    selector_f = SelectKBest(score_func=f_regression, k=target_k)
    selector_f.fit(X, y)
    f_scores = pd.DataFrame({
        'feature': feature_names,
        'score': selector_f.scores_
    }).sort_values('score', ascending=False)
    f_selected = set(f_scores.head(target_k)['feature'])
    
    # Method 2: Mutual Information
    print("2️  Running Mutual Information selection...")
    selector_mi = SelectKBest(score_func=mutual_info_regression, k=target_k)
    selector_mi.fit(X, y)
    mi_scores = pd.DataFrame({
        'feature': feature_names,
        'score': selector_mi.scores_
    }).sort_values('score', ascending=False)
    mi_selected = set(mi_scores.head(target_k)['feature'])
    
    # Method 3: Random Forest importance
    print("3️  Running Random Forest importance...")
    rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X, y)
    rf_scores = pd.DataFrame({
        'feature': feature_names,
        'score': rf.feature_importances_
    }).sort_values('score', ascending=False)
    rf_selected = set(rf_scores.head(target_k)['feature'])
    
    # Consensus voting
    feature_votes = {}
    for feature in feature_names:
        votes = sum([
            feature in f_selected,
            feature in mi_selected,
            feature in rf_selected
        ])
        feature_votes[feature] = votes
    
    # Sort by votes
    consensus = sorted(feature_votes.items(), key=lambda x: x[1], reverse=True)
    
    print("\n" + "="*60)
    print("FEATURE SELECTION RESULTS")
    print("="*60)
    print(f"\n{'Feature':<45} {'Votes':<8} {'Status'}")
    print("-" * 65)
    
    selected_features = []
    for feature, votes in consensus[:target_k]:
        indicator = "✓✓✓" if votes == 3 else "✓✓ " if votes == 2 else "✓  "
        print(f"{feature:<45} {votes}/3      {indicator}")
        selected_features.append(feature)
    
    print(f"\n✓ Selected {len(selected_features)} features")
    print(f"✓ Removed {len(feature_names) - len(selected_features)} features")
    
    return selected_features


def prepare_data(df, use_feature_selection=True, target_features=35):
    """
    Prepare data for modeling
    """
    print("\n" + "="*60)
    print("PREPARING DATA FOR MODELING")
    print("="*60)
    
    # Remove data leakage features
    leakage_cols = ['estimated_revenue_l365d', 'estimated_occupancy_l365d']
    for col in leakage_cols:
        if col in df.columns:
            print(f"  Removing '{col}' (data leakage risk)")
            df = df.drop(columns=[col])
    
    # Remove list columns that can't be used
    if 'amenities_list' in df.columns:
        df = df.drop(columns=['amenities_list'])
        print("  Removed 'amenities_list' (list column, not model-compatible)")
    
    # Remove redundant features
    redundant_cols = []
    
    if 'dist_from_center_km' in df.columns:
        redundant_cols.extend(['latitude', 'longitude'])
    
    if 'amenity_richness' in df.columns:
        redundant_cols.append('amenities_count')
    
    if 'response_quality_score' in df.columns:
        redundant_cols.extend(['host_response_rate', 'host_acceptance_rate'])
    
    for col in redundant_cols:
        if col in df.columns:
            print(f"  Removing redundant: '{col}'")
            df = df.drop(columns=[col])
    
    # Separate features and target
    if 'price' not in df.columns:
        raise ValueError("Price column not found!")
    
    X = df.drop(columns=['price'])
    y = df['price']
    
    print(f"\nTarget (price):")
    print(f"  Range: ${y.min():.2f} - ${y.max():.2f}")
    print(f"  Mean: ${y.mean():.2f}, Median: ${y.median():.2f}")
    
    # Encode categorical variables
    categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
    numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    
    print(f"\nFeatures before encoding:")
    print(f"  Categorical: {len(categorical_cols)}")
    print(f"  Numerical: {len(numerical_cols)}")
    print(f"  Total: {len(X.columns)}")
    
    print("\nEncoding categorical variables...")
    label_encoders = {}
    
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        label_encoders[col] = le
        print(f"  ✓ {col}: {len(le.classes_)} categories")
    
    # Handle missing values
    print("\nHandling missing values...")
    missing_counts = X.isnull().sum()
    missing_cols = missing_counts[missing_counts > 0]
    
    if len(missing_cols) > 0:
        print(f" Found {len(missing_cols)} columns with missing values:")
        for col, count in missing_cols.items():
            print(f"    - {col}: {count} missing")
        X = X.fillna(X.median())
        print("✓ Missing values filled with median")
    else:
        print("✓ No missing values found")
    
    # Feature selection
    if use_feature_selection:
        selected_features = select_best_features(
            X.values, y.values, X.columns.tolist(), target_k=target_features
        )
        X = X[selected_features]
        print(f"\n✓ Using {len(selected_features)} selected features")
    
    return X, y, label_encoders


def train_random_forest(X, y):
    """
    Train Random Forest model
    """
    print("\n" + "="*60)
    print("TRAINING RANDOM FOREST MODEL")
    print("="*60)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print(f"\nData split:")
    print(f"  Training: {len(X_train)} samples")
    print(f"  Testing: {len(X_test)} samples")
    
    # Train model with reduced overfitting
    print("\nTraining Random Forest Regressor...")
    model = RandomForestRegressor(
        n_estimators=200,      # More trees
        max_depth=10,          # Shallower to reduce overfitting
        min_samples_split=20,  # More conservative
        min_samples_leaf=8,    # More conservative
        max_features='sqrt',
        random_state=42,
        n_jobs=-1,
        verbose=0
    )
    
    model.fit(X_train, y_train)
    print("✓ Model trained!")
    
    # Evaluate
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    train_mae = mean_absolute_error(y_train, y_train_pred)
    train_r2 = r2_score(y_train, y_train_pred)
    test_mae = mean_absolute_error(y_test, y_test_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    
    print("\n Training Set:")
    print(f"   MAE:  ${train_mae:.2f}")
    print(f"   R²:   {train_r2:.4f}")
    
    print("\n Test Set (unseen data):")
    print(f"   MAE:  ${test_mae:.2f}")
    print(f"   R²:   {test_r2:.4f}")
    
    overfit_gap = train_r2 - test_r2
    print(f"\n Overfitting check:")
    print(f"   Gap: {overfit_gap:.4f}")
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\n" + "="*60)
    print("TOP 15 MOST IMPORTANT FEATURES")
    print("="*60)
    for idx, row in feature_importance.head(15).iterrows():
        print(f"  {row['feature']:.<45} {row['importance']:.4f}")
    
    return {
        'model': model,
        'train_mae': train_mae,
        'test_mae': test_mae,
        'train_r2': train_r2,
        'test_r2': test_r2,
        'overfitting_gap': overfit_gap,
        'X_test': X_test,
        'y_test': y_test,
        'y_pred': y_test_pred,
        'feature_importance': feature_importance
    }

def train_gradient_boosting(X, y):
    """
    Train Gradient Boosting model
    """
    print("\n" + "="*60)
    print("TRAINING GRADIENT BOOSTING MODEL")
    print("="*60)
    
    # ← ADD THIS: Split data (was missing!)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Train model with optimized parameters
    print("\nTraining Gradient Boosting Regressor...")
    model = GradientBoostingRegressor(
        n_estimators=200,      # Less stages (was 300)
        max_depth=3,           # Even shallower (was 4)
        learning_rate=0.02,    # Even slower (was 0.03)
        min_samples_split=20,  # More conservative (was 15)
        min_samples_leaf=8,    # More conservative (was 6)
        subsample=0.6,         # Less data (was 0.7)
        random_state=42,
        verbose=0
    )
    
    model.fit(X_train, y_train)
    print("✓ Model trained!")
    
    # Evaluate
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    train_mae = mean_absolute_error(y_train, y_train_pred)
    train_r2 = r2_score(y_train, y_train_pred)
    test_mae = mean_absolute_error(y_test, y_test_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    
    print("\n Training Set:")
    print(f"   MAE:  ${train_mae:.2f}")
    print(f"   R²:   {train_r2:.4f}")
    
    print("\n Test Set (unseen data):")
    print(f"   MAE:  ${test_mae:.2f}")
    print(f"   R²:   {test_r2:.4f}")
    
    overfit_gap = train_r2 - test_r2
    print(f"\n Overfitting check:")
    print(f"   Gap: {overfit_gap:.4f}")
    
    return {
        'model': model,
        'train_mae': train_mae,
        'test_mae': test_mae,
        'train_r2': train_r2,
        'test_r2': test_r2,
        'overfitting_gap': overfit_gap,
        'X_test': X_test,
        'y_test': y_test,
        'y_pred': y_test_pred
    }

def compare_models(rf_results, gb_results):
    """
    Compare both models and determine winner
    """
    print("\n" + "="*60)
    print("MODEL COMPARISON")
    print("="*60)
    
    print(f"\n{'Metric':<20} {'Random Forest':>15} {'Gradient Boost':>15} {'Winner':>12}")
    print("-" * 65)
    
    mae_winner = " winner GB" if gb_results['test_mae'] < rf_results['test_mae'] else "winner RF"
    print(f"{'Test MAE':<20} ${rf_results['test_mae']:>14.2f} ${gb_results['test_mae']:>14.2f} {mae_winner:>12}")
    
    r2_winner = "winner GB" if gb_results['test_r2'] > rf_results['test_r2'] else "winner RF"
    print(f"{'Test R²':<20} {rf_results['test_r2']:>15.4f} {gb_results['test_r2']:>15.4f} {r2_winner:>12}")
    
    overfit_winner = "winner GB" if gb_results['overfitting_gap'] < rf_results['overfitting_gap'] else "winner RF"
    print(f"{'Overfitting Gap':<20} {rf_results['overfitting_gap']:>15.4f} {gb_results['overfitting_gap']:>15.4f} {overfit_winner:>12}")
    
    # Determine overall winner
    if gb_results['test_mae'] < rf_results['test_mae']:
        improvement = rf_results['test_mae'] - gb_results['test_mae']
        print(f"\n Gradient Boosting wins by ${improvement:.2f}!")
        return 'gb', gb_results['model']
    else:
        difference = gb_results['test_mae'] - rf_results['test_mae']
        print(f"\n Random Forest wins by ${difference:.2f}!")
        return 'rf', rf_results['model']


def save_model(model, label_encoders, feature_cols, model_name="price_model"):
    """
    Save model and artifacts
    """
    print("\n" + "="*60)
    print("SAVING MODEL & ARTIFACTS")
    print("="*60)
    
    model_path = f'/files/cap_H_P/models/{model_name}.pkl'
    encoders_path = '/files/cap_H_P/models/label_encoders.pkl'
    columns_path = '/files/cap_H_P/models/feature_columns.pkl'
    
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"✓ Model saved: {model_path}")
    print(f"  File size: {os.path.getsize(model_path) / 1024:.2f} KB")
    
    with open(encoders_path, 'wb') as f:
        pickle.dump(label_encoders, f)
    print(f"✓ Encoders saved: {encoders_path}")
    
    with open(columns_path, 'wb') as f:
        pickle.dump(feature_cols, f)
    print(f"✓ Feature columns saved: {columns_path}")
    
    print("\n🔍 Testing model loading...")
    with open(model_path, 'rb') as f:
        pickle.load(f)
    print("✓ All files load successfully!")


def main():
    """Main function for training baseline model"""
    print("="*60)
    print("AIRBNB PRICE PREDICTION MODEL v4 (REFACTORED)")
    print("="*60)
    
    # Load data
    print("\nLoading data...")
    df = pd.read_csv("/files/cap_H_P/data/processed/listings_final_with_features.csv")
    print(f"✓ Loaded {len(df)} rows, {len(df.columns)} columns")
    
    # Feature engineering (now in separate module!)
    df = engineer_all_features(df, include_advanced=False)
    
    # Prepare data (using 45 features)
    X, y, label_encoders = prepare_data(df, use_feature_selection=True, target_features=45)
    
    # Train both models
    rf_results = train_random_forest(X, y)
    gb_results = train_gradient_boosting(X, y)
    
    # Compare and save best model
    winner_name, best_model = compare_models(rf_results, gb_results)
    save_model(best_model, label_encoders, X.columns.tolist())
    
    # Save feature importance
    if winner_name == 'rf':
        rf_results['feature_importance'].to_csv(
            '/files/cap_H_P/models/feature_importance.csv', 
            index=False
        )
    
    print("\n" + "="*60)
    print(" TRAINING COMPLETE!")
    print("="*60)


if __name__ == "__main__":
    main()
    
    # Load data
    print("\nLoading data...")
    df = pd.read_csv("/files/cap_H_P/data/processed/listings_features.csv")
    print(f"✓ Loaded {len(df)} rows, {len(df.columns)} columns")
    
    # Feature engineering (now in separate module!)
    df = engineer_all_features(df, include_advanced=False)
    
    # Prepare data (using 35 features instead of 25)
    X, y, label_encoders = prepare_data(df, use_feature_selection=True, target_features=45)
    
    # Train both models
    rf_results = train_random_forest(X, y)
    gb_results = train_gradient_boosting(X, y)
    
    # Compare and save best model
    winner_name, best_model = compare_models(rf_results, gb_results)
    save_model(best_model, label_encoders, X.columns.tolist())
    
    # Save feature importance
    if winner_name == 'rf':
        rf_results['feature_importance'].to_csv(
            '/files/cap_H_P/models/feature_importance.csv', 
            index=False
        )
    
    print("\n" + "="*60)
    print(" TRAINING COMPLETE!")
    print("="*60)