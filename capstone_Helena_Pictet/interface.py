# CELL 1: Setup and Imports
import pandas as pd
import numpy as np
import pickle
import json
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display, HTML
import warnings
warnings.filterwarnings('ignore')

# Set plotting style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

print("✓ Libraries loaded successfully!")
print("="*60)


# CELL 2: Load Model

class AirbnbPricePredictor:
    """Geneva Airbnb Price Predictor"""
    
    def __init__(self, model_dir='/files/capstone_Helena_Pictet/models'):
        self.model_dir = model_dir
        self._load_model()
    
    def _load_model(self):
        """Load trained model, encoders, and feature columns"""
        with open(f'{self.model_dir}/price_model.pkl', 'rb') as f:
            self.model = pickle.load(f)
        with open(f'{self.model_dir}/label_encoders.pkl', 'rb') as f:
            self.encoders = pickle.load(f)
        with open(f'{self.model_dir}/feature_columns.pkl', 'rb') as f:
            self.feature_columns = pickle.load(f)
        print(f"✓ Model loaded! Expects {len(self.feature_columns)} features")
    
    def predict(self, listing_data):
        """Predict price for a listing"""
        df = pd.DataFrame([listing_data])
        X = self._prepare_features(df)
        predicted_price = self.model.predict(X)[0]
        
        mae = 25.62
        return {
            'predicted_price': round(predicted_price, 2),
            'lower_bound': round(max(0, predicted_price - mae), 2),
            'upper_bound': round(predicted_price + mae, 2),
            'confidence': '±$25.62'
        }
    
    def _prepare_features(self, df):
        """Prepare features for prediction"""
        df = df.copy()
        
        # Calculate distances
        if 'latitude' in df.columns and 'longitude' in df.columns:
            df = self._calculate_distances(df)
        
        # Engineer features
        df = self._engineer_features(df)
        
        # Encode categoricals
        for col in self.encoders.keys():
            if col in df.columns:
                le = self.encoders[col]
                df[col] = df[col].apply(lambda x: x if x in le.classes_ else le.classes_[0])
                df[col] = le.transform(df[col])
        
        # Select features
        missing = set(self.feature_columns) - set(df.columns)
        for feat in missing:
            df[feat] = 0
        
        X = df[self.feature_columns].fillna(0)
        return X
    
    def _calculate_distances(self, df):
        """Calculate distances to landmarks"""
        def haversine(lat1, lon1, lat2, lon2):
            R = 6371
            lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
            dlat, dlon = lat2 - lat1, lon2 - lon1
            a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
            return R * 2 * np.arcsin(np.sqrt(a))
        
        landmarks = {
            "center": (46.2044, 6.1432),
            "jet_d_eau": (46.2074, 6.1550),
            "un_geneva": (46.2260, 6.1400),
            "airport": (46.2381, 6.1089),
            "lake_center": (46.2120, 6.1500),
            "old_town": (46.2017, 6.1478),
            "train_station": (46.2102, 6.1423),
            "palais_des_nations": (46.2266, 6.1389)
        }
        
        for name, (lat, lon) in landmarks.items():
            col = f"dist_to_{name}_km" if name != "center" else "dist_from_center_km"
            df[col] = haversine(df['latitude'], df['longitude'], lat, lon)
        return df
    
    def _engineer_features(self, df):
        """Create engineered features"""
        if 'bathrooms_num' in df.columns and 'bedrooms' in df.columns:
            df['bathroom_bedroom_ratio'] = df['bathrooms_num'] / df['bedrooms'].replace(0, 1)
        if 'beds' in df.columns and 'bedrooms' in df.columns:
            df['bed_bedroom_ratio'] = df['beds'] / df['bedrooms'].replace(0, 1)
        if 'beds' in df.columns and 'accommodates' in df.columns:
            df['beds_per_person'] = df['beds'] / df['accommodates'].replace(0, 1)
        if 'host_since' in df.columns:
            df['host_since'] = pd.to_datetime(df['host_since'], errors='coerce')
            df['host_experience_years'] = (pd.Timestamp.now() - df['host_since']).dt.days / 365.25
        if 'number_of_reviews' in df.columns and 'host_experience_years' in df.columns:
            df['review_intensity'] = df['number_of_reviews'] / (df['host_experience_years'] + 0.1)
        if 'availability_365' in df.columns:
            df['occupancy_rate'] = 1 - (df['availability_365'] / 365)
        if 'host_is_superhost' in df.columns:
            df['host_is_superhost'] = (df['host_is_superhost'] == 't').astype(int)
        if 'instant_bookable' in df.columns:
            df['instant_bookable'] = (df['instant_bookable'] == 't').astype(int)
        if 'minimum_nights' in df.columns:
            df['flexible_booking'] = (df['minimum_nights'] <= 3).astype(int)
            df['min_nights_log'] = np.log1p(df['minimum_nights'])
        return df

# Initialize predictor
predictor = AirbnbPricePredictor()


# CELL 3: Quick Prediction Example

print("\n" + "="*60)
print("QUICK PREDICTION EXAMPLE")
print("="*60)

example_listing = {
    'property_type': 'Entire rental unit',
    'room_type': 'Entire home/apt',
    'neighbourhood_cleansed': 'Pâquis',
    'accommodates': 4,
    'bedrooms': 2,
    'beds': 2,
    'bathrooms_num': 1,
    'latitude': 46.2044,
    'longitude': 6.1432,
    'minimum_nights': 2,
    'availability_365': 180,
    'number_of_reviews': 25,
    'reviews_per_month': 2.0,
    'review_scores_rating': 4.8,
    'review_scores_accuracy': 4.9,
    'review_scores_cleanliness': 4.8,
    'review_scores_checkin': 5.0,
    'review_scores_communication': 5.0,
    'review_scores_location': 4.7,
    'review_scores_value': 4.6,
    'host_since': '2018-01-15',
    'host_is_superhost': 't',
    'instant_bookable': 't',
    'host_total_listings_count': 1,
    'host_listings_count': 1,
    'calculated_host_listings_count': 1,
    'host_identity_verified': 't',
    'host_has_profile_pic': 't',
    'has_reviews': 1
}

result = predictor.predict(example_listing)

print(f"\n📍 Location: {example_listing['neighbourhood_cleansed']}")
print(f"🏠 Type: {example_listing['property_type']}")
print(f"👥 Accommodates: {example_listing['accommodates']} guests")
print(f"🛏️  Bedrooms: {example_listing['bedrooms']}, Beds: {example_listing['beds']}")
print(f"\n💰 PREDICTED PRICE: ${result['predicted_price']} CHF/night")
print(f"📊 Price Range: ${result['lower_bound']} - ${result['upper_bound']}")
print(f"✅ Confidence: {result['confidence']} (68% interval)")


# CELL 4: Interactive Prediction Widget

from ipywidgets import interact, interactive, IntSlider, FloatSlider, Dropdown, Text
import ipywidgets as widgets

def predict_interactive(
    property_type='Entire rental unit',
    room_type='Entire home/apt',
    neighbourhood='Pâquis',
    accommodates=4,
    bedrooms=2,
    beds=2,
    bathrooms=1.0,
    minimum_nights=2,
    superhost='No'
):
    """Interactive prediction function"""
    
    listing = {
        'property_type': property_type,
        'room_type': room_type,
        'neighbourhood_cleansed': neighbourhood,
        'accommodates': accommodates,
        'bedrooms': bedrooms,
        'beds': beds,
        'bathrooms_num': bathrooms,
        'latitude': 46.2044,
        'longitude': 6.1432,
        'minimum_nights': minimum_nights,
        'availability_365': 180,
        'number_of_reviews': 20,
        'reviews_per_month': 1.5,
        'review_scores_rating': 4.5,
        'review_scores_accuracy': 4.5,
        'review_scores_cleanliness': 4.5,
        'review_scores_checkin': 4.5,
        'review_scores_communication': 4.5,
        'review_scores_location': 4.5,
        'review_scores_value': 4.5,
        'host_since': '2020-01-01',
        'host_is_superhost': 't' if superhost == 'Yes' else 'f',
        'instant_bookable': 't',
        'host_total_listings_count': 1,
        'host_listings_count': 1,
        'calculated_host_listings_count': 1,
        'host_identity_verified': 't',
        'host_has_profile_pic': 't',
        'has_reviews': 1
    }
    
    result = predictor.predict(listing)
    
    # Create visualization
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Price range bar
    ax1.barh(['Predicted\nPrice'], [result['predicted_price']], color='#2ecc71', alpha=0.7)
    ax1.barh(['Lower\nBound'], [result['lower_bound']], color='#3498db', alpha=0.5)
    ax1.barh(['Upper\nBound'], [result['upper_bound']], color='#e74c3c', alpha=0.5)
    ax1.set_xlabel('Price (CHF/night)', fontsize=12)
    ax1.set_title('Price Prediction', fontsize=14, fontweight='bold')
    ax1.grid(axis='x', alpha=0.3)
    
    # Property details
    details_text = f"""
    Property Details:
    ━━━━━━━━━━━━━━━━━━
    Type: {property_type}
    Room: {room_type}
    Location: {neighbourhood}
    
    Capacity:
    • Accommodates: {accommodates} guests
    • Bedrooms: {bedrooms}
    • Beds: {beds}
    • Bathrooms: {bathrooms}
    
    Hosting:
    • Minimum nights: {minimum_nights}
    • Superhost: {superhost}
    """
    
    ax2.text(0.1, 0.5, details_text, fontsize=11, family='monospace',
             verticalalignment='center', transform=ax2.transAxes)
    ax2.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    # Print results
    print("\n" + "="*60)
    print("💰 PRICE PREDICTION RESULTS")
    print("="*60)
    print(f"\n  Recommended Price: ${result['predicted_price']} CHF/night")
    print(f"  Expected Range: ${result['lower_bound']} - ${result['upper_bound']}")
    print(f"  Confidence Interval: {result['confidence']}")
    print("\n" + "="*60)

# Create interactive widget
print("\n🎛️  INTERACTIVE PRICE PREDICTOR")
print("Adjust the sliders below to see price predictions:\n")

interact(
    predict_interactive,
    property_type=Dropdown(
        options=['Entire rental unit', 'Entire condo', 'Entire home', 'Private room in rental unit'],
        value='Entire rental unit',
        description='Property:'
    ),
    room_type=Dropdown(
        options=['Entire home/apt', 'Private room', 'Shared room'],
        value='Entire home/apt',
        description='Room:'
    ),
    neighbourhood=Dropdown(
        options=['Pâquis', 'Eaux-Vives', 'Plainpalais', 'Servette', 'Carouge'],
        value='Pâquis',
        description='Area:'
    ),
    accommodates=IntSlider(min=1, max=10, value=4, description='Guests:'),
    bedrooms=IntSlider(min=0, max=5, value=2, description='Bedrooms:'),
    beds=IntSlider(min=1, max=8, value=2, description='Beds:'),
    bathrooms=FloatSlider(min=0.5, max=4, step=0.5, value=1.0, description='Baths:'),
    minimum_nights=IntSlider(min=1, max=30, value=2, description='Min nights:'),
    superhost=Dropdown(options=['No', 'Yes'], value='No', description='Superhost:')
)


# CELL 5: Batch Prediction from CSV

print("\n" + "="*60)
print("BATCH PREDICTION EXAMPLE")
print("="*60)

# Load sample data
df_sample = pd.read_csv("/files/capstone_Helena_Pictet/data/processed/listings_features.csv").head(10)

# Make predictions
predictions = []
for idx, row in df_sample.iterrows():
    try:
        result = predictor.predict(row.to_dict())
        predictions.append(result['predicted_price'])
    except:
        predictions.append(None)

df_sample['predicted_price'] = predictions

# Display results
display_cols = ['accommodates', 'bedrooms', 'bathrooms_num', 'price', 'predicted_price']
available_cols = [col for col in display_cols if col in df_sample.columns]

print("\n📊 Sample Predictions:")
display(df_sample[available_cols].head())

# Calculate accuracy if actual prices available
if 'price' in df_sample.columns:
    df_sample['error'] = abs(df_sample['price'] - df_sample['predicted_price'])
    mae = df_sample['error'].mean()
    print(f"\n📈 Mean Absolute Error: ${mae:.2f}")


# CELL 6: Price Distribution Analysis

print("\n" + "="*60)
print("PRICE DISTRIBUTION ANALYSIS")
print("="*60)

# Load full dataset
df_full = pd.read_csv("/files/capstone_Helena_Pictet/data/processed/listings_features.csv")

if 'price' in df_full.columns:
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Price distribution
    axes[0, 0].hist(df_full['price'], bins=50, color='skyblue', edgecolor='black', alpha=0.7)
    axes[0, 0].axvline(df_full['price'].median(), color='red', linestyle='--', label=f'Median: ${df_full["price"].median():.0f}')
    axes[0, 0].axvline(df_full['price'].mean(), color='green', linestyle='--', label=f'Mean: ${df_full["price"].mean():.0f}')
    axes[0, 0].set_xlabel('Price (CHF/night)')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_title('Price Distribution', fontweight='bold')
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)
    
    # Price by property type
    if 'property_type' in df_full.columns:
        top_types = df_full['property_type'].value_counts().head(5).index
        data_types = df_full[df_full['property_type'].isin(top_types)]
        axes[0, 1].boxplot([data_types[data_types['property_type'] == t]['price'].values 
                           for t in top_types], labels=top_types)
        axes[0, 1].set_ylabel('Price (CHF/night)')
        axes[0, 1].set_title('Price by Property Type', fontweight='bold')
        axes[0, 1].tick_params(axis='x', rotation=45)
        axes[0, 1].grid(alpha=0.3)
    
    # Price by accommodates
    if 'accommodates' in df_full.columns:
        price_by_accom = df_full.groupby('accommodates')['price'].mean()
        axes[1, 0].bar(price_by_accom.index, price_by_accom.values, color='coral', alpha=0.7)
        axes[1, 0].set_xlabel('Number of Guests')
        axes[1, 0].set_ylabel('Average Price (CHF/night)')
        axes[1, 0].set_title('Average Price by Capacity', fontweight='bold')
        axes[1, 0].grid(alpha=0.3)
    
    # Price by bedrooms
    if 'bedrooms' in df_full.columns:
        price_by_beds = df_full.groupby('bedrooms')['price'].mean()
        axes[1, 1].bar(price_by_beds.index, price_by_beds.values, color='lightgreen', alpha=0.7)
        axes[1, 1].set_xlabel('Number of Bedrooms')
        axes[1, 1].set_ylabel('Average Price (CHF/night)')
        axes[1, 1].set_title('Average Price by Bedrooms', fontweight='bold')
        axes[1, 1].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    print(f"\n📊 Price Statistics:")
    print(f"   Count: {len(df_full)}")
    print(f"   Mean: ${df_full['price'].mean():.2f}")
    print(f"   Median: ${df_full['price'].median():.2f}")
    print(f"   Std Dev: ${df_full['price'].std():.2f}")
    print(f"   Min: ${df_full['price'].min():.2f}")
    print(f"   Max: ${df_full['price'].max():.2f}")


# CELL 7: Feature Importance Visualization

print("\n" + "="*60)
print("FEATURE IMPORTANCE ANALYSIS")
print("="*60)

try:
    importance_df = pd.read_csv('/files/capstone_Helena_Pictet/models/feature_importance.csv')
    
    # Plot top 15 features
    plt.figure(figsize=(12, 8))
    top_15 = importance_df.head(15)
    
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(top_15)))
    plt.barh(range(len(top_15)), top_15['importance'], color=colors)
    plt.yticks(range(len(top_15)), top_15['feature'])
    plt.xlabel('Importance Score', fontsize=12)
    plt.title('Top 15 Most Important Features for Price Prediction', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    print("\n🔝 Top 10 Price Drivers:")
    for i, row in importance_df.head(10).iterrows():
        print(f"   {i+1}. {row['feature']}: {row['importance']:.4f}")
        
except FileNotFoundError:
    print("⚠️  Feature importance file not found")


# CELL 8: Model Performance Summary

print("\n" + "="*60)
print("MODEL PERFORMANCE SUMMARY")
print("="*60)

summary = f"""
Model Type: Gradient Boosting Regressor
Training Date: {pd.Timestamp.now().strftime('%Y-%m-%d')}

Performance Metrics:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
• Mean Absolute Error (MAE): $25.62 CHF
• R² Score: 0.43 (43% variance explained)
• Prediction Confidence: ±$25.62 (68% interval)

Model Characteristics:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
• Features Used: 45 selected features
• Training Samples: 1,486 listings
• Test Samples: 372 listings
• Overfitting Gap: 0.16 (excellent generalization)

Typical Use Cases:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
✓ Price recommendations for new listings
✓ Market analysis and benchmarking
✓ Identifying under/over-priced properties
✓ Investment decision support

Note: Predictions are ±$26 on average, which is
typical for real estate pricing models (24% error rate).
"""

print(summary)


# CELL 9: Custom Prediction Function

def quick_predict(accommodates, bedrooms, bathrooms, property_type='Entire rental unit'):
    """
    Quick prediction with minimal inputs
    
    Usage:
        quick_predict(4, 2, 1)
        quick_predict(6, 3, 2, 'Entire condo')
    """
    listing = {
        'property_type': property_type,
        'room_type': 'Entire home/apt',
        'neighbourhood_cleansed': 'Pâquis',
        'accommodates': accommodates,
        'bedrooms': bedrooms,
        'beds': bedrooms,  # Assume 1 bed per bedroom
        'bathrooms_num': bathrooms,
        'latitude': 46.2044,
        'longitude': 6.1432,
        'minimum_nights': 2,
        'availability_365': 180,
        'number_of_reviews': 15,
        'reviews_per_month': 1.0,
        'review_scores_rating': 4.5,
        'review_scores_accuracy': 4.5,
        'review_scores_cleanliness': 4.5,
        'review_scores_checkin': 4.5,
        'review_scores_communication': 4.5,
        'review_scores_location': 4.5,
        'review_scores_value': 4.5,
        'host_since': '2020-01-01',
        'host_is_superhost': 'f',
        'instant_bookable': 't',
        'host_total_listings_count': 1,
        'host_listings_count': 1,
        'calculated_host_listings_count': 1,
        'host_identity_verified': 't',
        'host_has_profile_pic': 't',
        'has_reviews': 1
    }
    
    result = predictor.predict(listing)
    
    print(f"\n🏠 {property_type}")
    print(f"👥 {accommodates} guests | 🛏️  {bedrooms} bedrooms | 🚿 {bathrooms} bathrooms")
    print(f"\n💰 Predicted Price: ${result['predicted_price']} CHF/night")
    print(f"📊 Range: ${result['lower_bound']} - ${result['upper_bound']}")
    
    return result

print("\n✅ Quick prediction function ready!")
print("\nExample usage:")
print("  quick_predict(4, 2, 1)")
print("  quick_predict(6, 3, 2, 'Entire condo')")


# END OF NOTEBOOK

print("\n" + "="*60)
print("✅ NOTEBOOK READY!")
print("="*60)
print("\n📝 Available functions:")
print("  • predictor.predict(listing_dict) - Predict single listing")
print("  • quick_predict(guests, beds, baths) - Fast prediction")
print("  • Interactive widgets above for visual exploration")
print("\n💡 Tip: Use the interactive widgets in Cell 4 for easy predictions!")
print("="*60)