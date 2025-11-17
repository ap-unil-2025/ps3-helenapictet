import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.feature_selection import SelectKBest, f_regression, mutual_info_regression
import json

# New directory for saving models
os.makedirs('/files/capstone_Helena_Pictet/models', exist_ok=True)

def add_amenities_count(df):
    print("Adding amenities count feature...")
    
    def parse_amenities(text):
        try:
            return len(json.loads(text))
        except:
            return 0
    
    if 'amenities' in df.columns:
        df['amenities_count'] = df['amenities'].apply(parse_amenities)
        df.drop(columns=['amenities'], inplace=True)
        print(f"✓ Created amenities_count (range: {df['amenities_count'].min()} - {df['amenities_count'].max()})")
    
    return df


def feature_engineering(df):
    """Create additional useful features"""
    
    df = df.copy()
    
    # 1. Host experience
    if 'host_since' in df.columns:
        df['host_since'] = pd.to_datetime(df['host_since'], errors='coerce')
        df['host_experience_years'] = (pd.Timestamp.now() - df['host_since']).dt.days / 365.25
        df['host_experience_years'] = df['host_experience_years'].fillna(df['host_experience_years'].median())
        df = df.drop(columns=['host_since'])
        print("✓ Created 'host_experience_years'")
    
    # 2. Reviews intensity
    if 'number_of_reviews' in df.columns and 'host_experience_years' in df.columns:
        df['review_intensity'] = df['number_of_reviews'] / (df['host_experience_years'] + 0.1)
        print("✓ Created 'review_intensity'")
    
    # 3. Occupancy rate
    if 'availability_365' in df.columns:
        df['occupancy_rate'] = 1 - (df['availability_365'] / 365)
        print("✓ Created 'occupancy_rate'")
    
    print(f"Dataset now has {len(df.columns)} columns")
    
    return df


def add_enhanced_features(df): 
    
    print("\n" + "="*60)
    print("ENHANCED FEATURE ENGINEERING")
    print("="*60)
    
    # 1. Price per person (efficiency metric)
    df['price_per_person'] = df['price'] / df['accommodates'].replace(0, 1)
    print("✓ Created 'price_per_person'")
    
    # 2. Bathroom to bedroom ratio (luxury indicator)
    df['bathroom_bedroom_ratio'] = (df['bathrooms_num'] / df['bedrooms'].replace(0, 1))
    print("✓ Created 'bathroom_bedroom_ratio'")

    # 3. Bed to bedroom ratio (space efficiency)
    df['bed_bedroom_ratio'] = (df['beds'] / df['bedrooms'].replace(0, 1))
    print("✓ Created 'bed_bedroom_ratio'")
    
    # 4. Space per person (capacity vs accommodation)
    df['beds_per_person'] = df['beds'] / df['accommodates'].replace(0, 1)
    print("✓ Created 'beds_per_person'")
    
    # 5. Superhost indicator
    if 'host_is_superhost' in df.columns:
        df['is_superhost'] = (df['host_is_superhost'] == 't').astype(int)
        print("✓ Created 'is_superhost'")
    
    # 6. Response quality score
    if 'host_response_rate' in df.columns and 'host_acceptance_rate' in df.columns:
        response_rate = pd.to_numeric(
            df['host_response_rate'].astype(str).str.rstrip('%'), 
            errors='coerce'
        ) / 100
        acceptance_rate = pd.to_numeric(
            df['host_acceptance_rate'].astype(str).str.rstrip('%'), 
            errors='coerce'
        ) / 100
        
        df['response_quality_score'] = (response_rate + acceptance_rate) / 2
        df['response_quality_score'].fillna(df['response_quality_score'].median(), inplace=True)
        print("✓ Created 'response_quality_score'")
    
    # 7. Review recency
    if 'last_review' in df.columns:
        df['last_review'] = pd.to_datetime(df['last_review'], errors='coerce')
        reference_date = df['last_review'].max()
        df['days_since_last_review'] = (reference_date - df['last_review']).dt.days
        df['days_since_last_review'].fillna(9999, inplace=True)
        df['review_recency_score'] = 1 / (1 + df['days_since_last_review'] / 365)
        print("✓ Created 'review_recency_score'")
    
    # 8. Distance from city center (Geneva)
    city_center_lat = 46.2044
    city_center_lon = 6.1432
    
    if 'latitude' in df.columns and 'longitude' in df.columns:
        df['dist_from_center_km'] = haversine_distance(
            df['latitude'], df['longitude'],
            city_center_lat, city_center_lon
        )
        print("✓ Created 'dist_from_center_km'")
    
    # 9. Amenity richness categories
    if 'amenities_count' in df.columns:
        df['amenity_richness'] = pd.cut(
            df['amenities_count'],
            bins=[0, 20, 40, 100],
            labels=['basic', 'moderate', 'luxury'],
            include_lowest=True
        )
        print("✓ Created 'amenity_richness'")
    
    # 10. High-demand property type indicator
    common_types = ['Entire rental unit', 'Entire condo', 'Entire home', 
                    'Private room in rental unit', 'Entire apartment']
    if 'property_type' in df.columns:
        df['is_common_property_type'] = df['property_type'].isin(common_types).astype(int)
        print("✓ Created 'is_common_property_type'")
    
    # 11. Review quality indicator
    if 'number_of_reviews' in df.columns and 'reviews_per_month' in df.columns:
        df['has_regular_reviews'] = (
            (df['number_of_reviews'] > 5) & 
            (df['reviews_per_month'] > 0.5)
        ).astype(int)
        print("✓ Created 'has_regular_reviews'")
    
    # 12. Instant bookable indicator
    if 'instant_bookable' in df.columns:
        df['is_instant_bookable'] = (df['instant_bookable'] == 't').astype(int)
        print("✓ Created 'is_instant_bookable'")
    
    # 13. Minimum nights flexibility
    if 'minimum_nights' in df.columns:
        df['flexible_booking'] = (df['minimum_nights'] <= 3).astype(int)
        df['min_nights_log'] = np.log1p(df['minimum_nights'])
        print("✓ Created 'flexible_booking' and 'min_nights_log'")
    
    print(f"\n✓ Feature engineering complete!")
    print(f"  Dataset now has {df.shape[1]} columns")
    
    return df


def haversine_distance(lat1, lon1, lat2, lon2):
    """Calculate distance between two points using Haversine formula"""
    R = 6371  # Earth's radius in kilometers
    
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a))
    
    return R * c


def select_best_features(X, y, feature_names, target_k=25):
    """
    Select the best K features using multiple methods and consensus
    """
    print("\n" + "="*60)
    print("INTELLIGENT FEATURE SELECTION")
    print("="*60)
    print(f"Starting features: {len(feature_names)}")
    print(f"Target features: {target_k}")
    
    # Method 1: F-statistic (univariate)
    print("\n1️⃣  Running F-statistic selection...")
    selector_f = SelectKBest(score_func=f_regression, k=target_k)
    selector_f.fit(X, y)
    f_scores = pd.DataFrame({
        'feature': feature_names,
        'score': selector_f.scores_
    }).sort_values('score', ascending=False)
    f_selected = set(f_scores.head(target_k)['feature'])
    
    # Method 2: Mutual Information
    print("2️⃣  Running Mutual Information selection...")
    selector_mi = SelectKBest(score_func=mutual_info_regression, k=target_k)
    selector_mi.fit(X, y)
    mi_scores = pd.DataFrame({
        'feature': feature_names,
        'score': selector_mi.scores_
    }).sort_values('score', ascending=False)
    mi_selected = set(mi_scores.head(target_k)['feature'])
    
    # Method 3: Random Forest importance
    print("3️⃣  Running Random Forest importance...")
    rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X, y)
    rf_scores = pd.DataFrame({
        'feature': feature_names,
        'score': rf.feature_importances_
    }).sort_values('score', ascending=False)
    rf_selected = set(rf_scores.head(target_k)['feature'])
    
    # Consensus: count votes
    feature_votes = {}
    for feature in feature_names:
        votes = 0
        if feature in f_selected:
            votes += 1
        if feature in mi_selected:
            votes += 1
        if feature in rf_selected:
            votes += 1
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


def prepare_data(df, use_feature_selection=True, target_features=25):
    """Prepare data for modeling with optional feature selection"""
    
    print("\n" + "="*60)
    print("PREPARING DATA FOR MODELING")
    print("="*60)
    
    # Remove data leakage features
    leakage_cols = ['estimated_revenue_l365d', 'estimated_occupancy_l365d']
    for col in leakage_cols:
        if col in df.columns:
            print(f"⚠️  Removing '{col}' (data leakage risk)")
            df = df.drop(columns=[col])
    
    # Remove redundant features (based on enhanced features)
    redundant_cols = []
    
    # If we have dist_from_center, we don't need raw coordinates
    if 'dist_from_center_km' in df.columns:
        redundant_cols.extend(['latitude', 'longitude'])
    
    # If we have amenity_richness, don't need raw count
    if 'amenity_richness' in df.columns:
        redundant_cols.append('amenities_count')
    
    # If we have availability_category, don't need raw availability
    if 'availability_category' in df.columns:
        redundant_cols.append('availability_365')
    
    # Remove host_portfolio_size categorical if we keep host_total_listings_count
    if 'host_portfolio_size' in df.columns:
        redundant_cols.append('host_total_listings_count')
    
    # Remove individual response rates if we have combined score
    if 'response_quality_score' in df.columns:
        redundant_cols.extend(['host_response_rate', 'host_acceptance_rate'])
    
    for col in redundant_cols:
        if col in df.columns:
            print(f"🗑️  Removing redundant: '{col}'")
            df = df.drop(columns=[col])
    
    # Separate features and target
    if 'price' not in df.columns:
        raise ValueError("Price column not found!")
    
    X = df.drop(columns=['price'])
    y = df['price']
    
    print(f"\nTarget (price):")
    print(f"  Range: ${y.min():.2f} - ${y.max():.2f}")
    print(f"  Mean: ${y.mean():.2f}, Median: ${y.median():.2f}")
    
    # Identify column types
    categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
    numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    
    print(f"\nFeatures before encoding:")
    print(f"  Categorical: {len(categorical_cols)}")
    print(f"  Numerical: {len(numerical_cols)}")
    print(f"  Total: {len(X.columns)}")
    
    # Encode categorical variables
    print("\nEncoding categorical variables...")
    label_encoders = {}
    
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        label_encoders[col] = le
        print(f"  ✓ {col}: {len(le.classes_)} categories")
    
    # Feature selection
    if use_feature_selection:
        selected_features = select_best_features(
            X.values, y.values, X.columns.tolist(), target_k=target_features
        )
        X = X[selected_features]
        print(f"\n✓ Using {len(selected_features)} selected features")
    
    return X, y, label_encoders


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
    print(f"TOP {min(15, len(feature_importance))} MOST IMPORTANT FEATURES")
    print("="*60)
    for idx, row in feature_importance.head(15).iterrows():
        print(f"  {row['feature']:.<45} {row['importance']:.4f}")
    
    return model, label_encoders, feature_importance, X, X_test, y_test, y_test_pred


def save_model(model, label_encoders, feature_cols):
    """Save model, encoders, and metadata"""
    
    print("\n" + "="*60)
    print("SAVING MODEL & ARTIFACTS")
    print("="*60)
    
    model_path = '/files/capstone_Helena_Pictet/models/price_model.pkl'
    encoders_path = '/files/capstone_Helena_Pictet/models/label_encoders.pkl'
    columns_path = '/files/capstone_Helena_Pictet/models/feature_columns.pkl'
    
    # Save model
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"✓ Model saved: {model_path}")
    print(f"  File size: {os.path.getsize(model_path) / 1024:.2f} KB")
    
    # Save encoders
    with open(encoders_path, 'wb') as f:
        pickle.dump(label_encoders, f)
    print(f"✓ Encoders saved: {encoders_path}")
    print(f"  File size: {os.path.getsize(encoders_path) / 1024:.2f} KB")
    
    # Save feature columns
    with open(columns_path, 'wb') as f:
        pickle.dump(feature_cols, f)
    print(f"✓ Feature columns saved: {columns_path}")
    
    # Test loading
    print("\n🔍 Testing model loading...")
    with open(model_path, 'rb') as f:
        test_model = pickle.load(f)
    with open(encoders_path, 'rb') as f:
        test_encoders = pickle.load(f)
    print("✓ All files load successfully!")


if __name__ == "__main__":
    print("="*60)
    print("AIRBNB PRICE PREDICTION MODEL v3 (OPTIMIZED)")
    print("="*60)
    
    # Load data
    print("\nLoading data...")
    df = pd.read_csv("/files/capstone_Helena_Pictet/data/processed/listings_complete.csv")
    print(f"✓ Loaded {len(df)} rows, {len(df.columns)} columns")
    
    # Add amenities count
    df = add_amenities_count(df)
    
    # Feature engineering
    df = feature_engineering(df)
    df = add_enhanced_features(df)

    # Prepare data WITH feature selection (set to False to use all features)
    X, y, label_encoders = prepare_data(df, use_feature_selection=True, target_features=25)
    
    # Train model
    model, label_encoders, feature_importance, X_full, X_test, y_test, y_pred = train_model(X, y)
    
    # Save everything
    save_model(model, label_encoders, X_full.columns.tolist())
    
    # Save feature importance
    feature_importance.to_csv('/files/capstone_Helena_Pictet/models/feature_importance.csv', index=False)
    
    print("\n" + "="*60)
    print("✅ TRAINING COMPLETE!")
    print("="*60)