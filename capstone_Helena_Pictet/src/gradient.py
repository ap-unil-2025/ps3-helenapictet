"""
Updated train_model.py - Add Gradient Boosting comparison
Just add the changes marked with # NEW or # MODIFIED
"""

# ... (keep all your existing imports and functions) ...

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor  # MODIFIED: added GradientBoostingRegressor

# ... (keep all your existing functions: add_amenities_count, feature_engineering, etc.) ...


def train_model(X, y):
    """Train Random Forest model with optimized hyperparameters"""
    
    print("\n" + "="*60)
    print("TRAINING OPTIMIZED MODEL")
    print("="*60)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print(f"\nData split:")
    print(f"  Training: {len(X_train)} samples")
    print(f"  Testing: {len(X_test)} samples")
    
    # Train Random Forest
    print("\nTraining Random Forest Regressor...")
    model = RandomForestRegressor(
        n_estimators=150,
        max_depth=15,
        min_samples_split=10,
        min_samples_leaf=4,
        max_features='sqrt',
        random_state=42,
        n_jobs=-1,
        verbose=0
    )
    
    model.fit(X_train, y_train)
    print("✓ Model trained!")
    
    # Predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # Evaluation
    print("\n" + "="*60)
    print("MODEL PERFORMANCE")
    print("="*60)
    
    # Training metrics
    train_mae = mean_absolute_error(y_train, y_train_pred)
    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
    train_r2 = r2_score(y_train, y_train_pred)
    
    # Test metrics
    test_mae = mean_absolute_error(y_test, y_test_pred)
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
    test_r2 = r2_score(y_test, y_test_pred)
    
    print("\n📊 Training Set:")
    print(f"   MAE:  ${train_mae:.2f}")
    print(f"   RMSE: ${train_rmse:.2f}")
    print(f"   R²:   {train_r2:.4f}")
    
    print("\n📊 Test Set (unseen data):")
    print(f"   MAE:  ${test_mae:.2f}")
    print(f"   RMSE: ${test_rmse:.2f}")
    print(f"   R²:   {test_r2:.4f}")
    
    # Check for overfitting
    overfit_gap = train_r2 - test_r2
    print(f"\n🔍 Overfitting check:")
    print(f"   Gap between train/test R²: {overfit_gap:.4f}")
    if overfit_gap < 0.15:
        print(f"   ✓ Excellent! Model generalizes well")
    elif overfit_gap < 0.30:
        print(f"   ✓ Good (some overfitting is acceptable)")
    else:
        print(f"   ⚠️  Significant overfitting detected")
    
    print(f"\n💡 Interpretation:")
    print(f"   - Average prediction error: ${test_mae:.2f}/night")
    print(f"   - Model explains {test_r2*100:.1f}% of price variance")
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\n" + "="*60)
    print(f"TOP 15 MOST IMPORTANT FEATURES")
    print("="*60)
    for idx, row in feature_importance.head(15).iterrows():
        print(f"  {row['feature']:.<45} {row['importance']:.4f}")
    
    # NEW: Return results for comparison
    rf_results = {
        'model': model,
        'test_mae': test_mae,
        'test_r2': test_r2,
        'train_r2': train_r2,
        'overfitting_gap': overfit_gap,
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'y_pred': y_test_pred
    }
    
    return model, label_encoders, feature_importance, X, X_test, y_test, y_test_pred, rf_results  # MODIFIED


# NEW: Add Gradient Boosting function
def train_gradient_boosting(X, y):
    """Train Gradient Boosting model"""
    
    print("\n" + "="*60)
    print("TRAINING GRADIENT BOOSTING MODEL")
    print("="*60)
    
    # Split data (same split as RF)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print("\nTraining Gradient Boosting Regressor...")
    gb_model = GradientBoostingRegressor(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        min_samples_split=10,
        min_samples_leaf=4,
        subsample=0.8,
        random_state=42,
        verbose=0
    )
    
    gb_model.fit(X_train, y_train)
    print("✓ Model trained!")
    
    # Predictions
    y_test_pred = gb_model.predict(X_test)
    
    # Evaluation
    test_mae = mean_absolute_error(y_test, y_test_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    
    print("\n📊 Gradient Boosting Test Results:")
    print(f"   MAE:  ${test_mae:.2f}")
    print(f"   R²:   {test_r2:.4f}")
    
    gb_results = {
        'model': gb_model,
        'test_mae': test_mae,
        'test_r2': test_r2,
        'y_pred': y_test_pred
    }
    
    return gb_model, gb_results


# NEW: Comparison function
def compare_models(rf_results, gb_results):
    """Compare RF vs GB"""
    
    print("\n" + "="*60)
    print("MODEL COMPARISON")
    print("="*60)
    
    print(f"\n{'Metric':<20} {'Random Forest':>15} {'Gradient Boost':>15} {'Winner':>12}")
    print("-" * 65)
    
    mae_winner = "🏆 GB" if gb_results['test_mae'] < rf_results['test_mae'] else "🏆 RF"
    print(f"{'Test MAE':<20} ${rf_results['test_mae']:>14.2f} ${gb_results['test_mae']:>14.2f} {mae_winner:>12}")
    
    r2_winner = "🏆 GB" if gb_results['test_r2'] > rf_results['test_r2'] else "🏆 RF"
    print(f"{'Test R²':<20} {rf_results['test_r2']:>15.4f} {gb_results['test_r2']:>15.4f} {r2_winner:>12}")
    
    if gb_results['test_mae'] < rf_results['test_mae']:
        improvement = rf_results['test_mae'] - gb_results['test_mae']
        print(f"\n✅ Gradient Boosting wins by ${improvement:.2f}!")
    else:
        print(f"\n✅ Random Forest is better, keep using it!")


# ... (keep your existing save_model function) ...


if __name__ == "__main__":
    print("="*60)
    print("AIRBNB PRICE PREDICTION MODEL v3 (OPTIMIZED)")
    print("="*60)
    
    # Load data
    print("\nLoading data...")
    df = pd.read_csv("/files/capstone_Helena_Pictet/data/processed/listings_complete_optimized.csv")
    print(f"✓ Loaded {len(df)} rows, {len(df.columns)} columns")
    
    # Add amenities count
    df = add_amenities_count(df)
    
    # Feature engineering
    df = feature_engineering(df)
    df = add_enhanced_features(df)

    # Prepare data WITH feature selection
    X, y, label_encoders = prepare_data(df, use_feature_selection=True, target_features=25)
    
    # Train Random Forest
    model, label_encoders, feature_importance, X_full, X_test, y_test, y_pred, rf_results = train_model(X, y)
    
    # NEW: Train Gradient Boosting
    gb_model, gb_results = train_gradient_boosting(X, y)
    
    # NEW: Compare models
    compare_models(rf_results, gb_results)
    
    # Save the BETTER model
    print("\n" + "="*60)
    print("SAVING BEST MODEL")
    print("="*60)
    
    if gb_results['test_mae'] < rf_results['test_mae']:
        print("Saving Gradient Boosting model (better performance)")
        save_model(gb_model, label_encoders, X_full.columns.tolist())
    else:
        print("Saving Random Forest model (better performance)")
        save_model(model, label_encoders, X_full.columns.tolist())
    
    # Save feature importance
    feature_importance.to_csv('/files/capstone_Helena_Pictet/models/feature_importance.csv', index=False)
    
    print("\n" + "="*60)
    print("✅ TRAINING COMPLETE!")
    print("="*60)