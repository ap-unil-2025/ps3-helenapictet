

import pandas as pd
import numpy as np
import os
import json

def load_and_clean_data(filepath):
    """Load and clean Airbnb data for price prediction"""
    df = pd.read_csv(filepath)
    print(f"Starting with {len(df)} rows and {len(df.columns)} columns")
    
    # 1. Drop unnecessary columns
    drop_cols = ['listing_url', 'scrape_id', 'last_scraped', 'picture_url',
                 'host_url', 'host_thumbnail_url', 'host_picture_url',
                 'host_neighbourhood', 'host_verifications', 'neighbourhood_group_cleansed',
                 'calendar_updated', 'source', 'name', 'description',
                 'neighborhood_overview', 'host_id', 'host_name', 'host_location',
                 'host_about', 'neighbourhood', 'bathrooms', 'host_response_time',
                 'maximum_nights', 'minimum_minimum_nights', 'maximum_minimum_nights',
                 'minimum_maximum_nights', 'maximum_maximum_nights',
                 'minimum_nights_avg_ntm', 'maximum_nights_avg_ntm',
                 'has_availability', 'availability_30', 'availability_60',
                 'availability_90', 'number_of_reviews_ltm', 'number_of_reviews_l30d',
                 'availability_eoy', 'number_of_reviews_ly',
                 'first_review', 'last_review', 'calendar_last_scraped',
                 'license', 'calculated_host_listings_count_entire_homes',
                 'calculated_host_listings_count_private_rooms',
                 'calculated_host_listings_count_shared_rooms','estimated_revenue_l365d',
                 'estimated_occupancy_l365d', 'review_scores_rating', 'review_scores_accuracy',
                 'review_scores_cleanliness', 'review_scores_checkin', 'review_scores_communication',
                 'review_scores_location', 'review_scores_value','reviews_per_month']
    
    df.drop(columns=[col for col in drop_cols if col in df.columns], inplace=True)

    # 2. Clean price column (remove $ and convert to float)
    print("\nCleaning price column...")
    df['price'] = df['price'].replace(r'[\$,]', '', regex=True).astype(float)
    
    # 3. Clean bathrooms_text (extract number)
    print("Cleaning bathrooms...")
    df['bathrooms_num'] = df['bathrooms_text'].str.extract(r'(\d+\.?\d*)').astype(float)
    df.drop(columns=['bathrooms_text'], inplace=True)
    
    # 4. Clean percentage columns
    for col in ['host_response_rate', 'host_acceptance_rate']:
        if col in df.columns:
            df[col] = df[col].str.rstrip('%').astype(float) / 100
    
    # 5. Convert boolean columns
    bool_cols = ['host_is_superhost', 'host_has_profile_pic', 
                 'host_identity_verified', 'instant_bookable']
    for col in bool_cols:
        if col in df.columns:
            df[col] = df[col].map({'t': 1, 'f': 0, True: 1, False: 0})
    
    # 6. Remove extreme outliers in price (optional - adjust thresholds)
    print(f"\nPrice range before outlier removal: ${df['price'].min()} - ${df['price'].max()}")
    df = df[(df['price'] >= 10) & (df['price'] <= df['price'].quantile(0.99))].copy()
    print(f"Price range after outlier removal: ${df['price'].min()} - ${df['price'].max()}")
    
    print(f"\nFinal dataset: {len(df)} rows and {len(df.columns)} columns")
    print(f"Missing values:\n{df.isnull().sum()[df.isnull().sum() > 0]}")
    
    return df

def handle_missing_values(df):
    """Handle missing values in the cleaned dataset"""

    # Always work on a copy to avoid chained-assignment issues
    df = df.copy()

    print("=" * 60)
    print("=" * 60)

    initial_rows = len(df)
    print(f"\nStarting with {initial_rows} rows")

    # 1. Numeric features → median
    print("\n1. Filling numeric features with median...")
    numeric_fill = ['bedrooms', 'beds', 'bathrooms_num']

    for col in numeric_fill:
        if col in df.columns:
            median_val = df[col].median()
            missing_count = df[col].isna().sum()
            df[col] = df[col].fillna(median_val)   # ✅ ASSIGN BACK
            print(f"   {col}: filled {missing_count} with median ({median_val})")

    # 2. Host response / acceptance rates
    print("\n2. Filling host rates with median...")
    rate_cols = ['host_response_rate', 'host_acceptance_rate']

    for col in rate_cols:
        if col in df.columns:
            median_val = df[col].median()
            missing_count = df[col].isna().sum()
            df[col] = df[col].fillna(median_val)   # ✅ NO inplace
            print(f"   {col}: filled {missing_count} with median ({median_val:.2f})")

    # 3. Host superhost flag
    print("\n3. Filling host_is_superhost with 0 (not superhost)...")
    if 'host_is_superhost' in df.columns:
        missing_count = df['host_is_superhost'].isna().sum()
        df['host_is_superhost'] = df['host_is_superhost'].fillna(0)
        print(f"   Filled {missing_count} missing values")

    # 4. Final check
    print("\n5. Checking for remaining missing values...")
    remaining_missing = df.isna().sum()
    remaining_missing = remaining_missing[remaining_missing > 0]

    if len(remaining_missing) > 0:
        print("   WARNING: Still have missing values:")
        for col, count in remaining_missing.items():
            print(f"      {col}: {count}")
    else:
        print("   ✓ No missing values remaining!")

    return df

# Deleting extreme outliers from the dataset to improve model training
# Firstly, will remove price outliers using the IQR method.
# Then, will check for other feature outliers (e.g., accommodates, bedrooms) and remove extreme cases.


def optimize_data_before_training(df, output_path=None):
    """
    Remove price and other feature outliers and optionally save an intermediate CSV.
    """
    print("\n" + "="*60)
    print("REMOVING PRICE OUTLIERS")
    print("="*60)
    
    original_size = len(df)
    
    print(f"\nPrice distribution BEFORE:")
    print(f"  Mean: ${df['price'].mean():.2f}")
    print(f"  Median: ${df['price'].median():.2f}")
    print(f"  Min: ${df['price'].min():.2f}")
    print(f"  Max: ${df['price'].max():.2f}")
    print(f"  Std: ${df['price'].std():.2f}")
    
    # IQR method for price outliers
    Q1 = df['price'].quantile(0.25)
    Q3 = df['price'].quantile(0.75)
    IQR = Q3 - Q1
    
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    print(f"\nIQR Analysis:")
    print(f"  Q1: ${Q1:.2f}")
    print(f"  Q3: ${Q3:.2f}")
    print(f"  IQR: ${IQR:.2f}")
    print(f"  Lower bound: ${max(0, lower_bound):.2f}")
    print(f"  Upper bound: ${upper_bound:.2f}")
    
    # Remove price outliers
    df_clean = df[(df['price'] >= max(0, lower_bound)) & (df['price'] <= upper_bound)].copy()
    
    removed = original_size - len(df_clean)
    print(f"\n✓ Removed {removed} price outliers ({removed/original_size*100:.1f}%)")
    
    print(f"\nPrice distribution AFTER:")
    print(f"  Mean: ${df_clean['price'].mean():.2f}")
    print(f"  Median: ${df_clean['price'].median():.2f}")
    print(f"  Min: ${df_clean['price'].min():.2f}")
    print(f"  Max: ${df_clean['price'].max():.2f}")
    print(f"  Std: ${df_clean['price'].std():.2f}")
    
    # 2. REMOVE OTHER FEATURE OUTLIERS
    print("\n" + "="*60)
    print("CHECKING FEATURE OUTLIERS")
    print("="*60)
    
    # Check accommodates (unlikely to have >12 guests)
    if 'accommodates' in df_clean.columns:
        outlier_accom = df_clean[df_clean['accommodates'] > 12]
        if len(outlier_accom) > 0:
            print(f"⚠️  Found {len(outlier_accom)} listings with >12 accommodates")
            df_clean = df_clean[df_clean['accommodates'] <= 12]
            print(f"✓ Removed extreme accommodates outliers")
    
    # Check bedrooms (unlikely to have >8)
    if 'bedrooms' in df_clean.columns:
        outlier_beds = df_clean[df_clean['bedrooms'] > 8]
        if len(outlier_beds) > 0:
            print(f"⚠️  Found {len(outlier_beds)} listings with >8 bedrooms")
            df_clean = df_clean[df_clean['bedrooms'] <= 8]
            print(f"✓ Removed extreme bedroom outliers")
    
    print("\n" + "="*60)
    print("SAVING CLEANED DATA (OPTIONAL)")
    print("="*60)
    
    if output_path is not None:
        # Make sure directory exists
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # Delete old file if it exists
        if os.path.exists(output_path):
            os.remove(output_path)
            print(f"🗑️  Deleted old file: {output_path}")
        
        # Save new cleaned data
        df_clean.to_csv(output_path, index=False)
        print(f"✓ Saved cleaned data: {output_path}")
    
    print(f"✓ Final dataset: {len(df_clean)} rows ({len(df_clean.columns)} columns)")
    print(f"\n💡 Total outliers removed: {original_size - len(df_clean)} "
          f"({(original_size - len(df_clean))/original_size*100:.1f}%)")
    
    return df_clean


def add_amenities_count(df):
    """
    Parse amenities JSON into a list and count total amenities
    """
    print("Adding amenities_list + amenities_count features...")

    def parse_amenities(text):
        # Handle already-parsed lists, missing values, and JSON strings
        if isinstance(text, list):
            return text
        try:
            if pd.isna(text):
                return []
            return json.loads(text)
        except Exception:
            return []

    if 'amenities' in df.columns:
        # 1) create list column
        df['amenities_list'] = df['amenities'].apply(parse_amenities)
        # 2) count how many amenities each listing has
        df['amenities_count'] = df['amenities_list'].apply(len)
        # 3) drop raw string column
        df.drop(columns=['amenities'], inplace=True)

        print(
            f"✓ Created amenities_list + amenities_count "
            f"(range: {df['amenities_count'].min()} - {df['amenities_count'].max()})"
        )

    return df


def haversine_distance(lat1, lon1, lat2, lon2):
    """
    Calculate distance between two points using Haversine formula
    Returns distance in kilometers
    """
    R = 6371  # Earth's radius in kilometers
    
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a))
    
    return R * c


def create_basic_features(df):
    """
    Create basic time-based and host-related features
    """
    print("\n" + "="*60)
    print("BASIC FEATURE ENGINEERING")
    print("="*60)
    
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


def create_enhanced_features(df): 
    
    # 1. Bathroom to bedroom ratio (luxury indicator)
    if 'bathrooms_num' in df.columns and 'bedrooms' in df.columns:
        df['bathroom_bedroom_ratio'] = df['bathrooms_num'] / df['bedrooms'].replace(0, 1)
        print("✓ Created 'bathroom_bedroom_ratio'")

    # 2. Bed to bedroom ratio (space efficiency)
    if 'beds' in df.columns and 'bedrooms' in df.columns:
        df['bed_bedroom_ratio'] = df['beds'] / df['bedrooms'].replace(0, 1)
        print("✓ Created 'bed_bedroom_ratio'")
    
    # 3. Beds per person (capacity indicator)
    if 'beds' in df.columns and 'accommodates' in df.columns:
        df['beds_per_person'] = df['beds'] / df['accommodates'].replace(0, 1)
        print("✓ Created 'beds_per_person'")
    
    # 4. Superhost indicator
    if 'host_is_superhost' in df.columns:
        df['is_superhost'] = (df['host_is_superhost'] == 1).astype(int)
        print("✓ Created 'is_superhost'")
    
    # 5. Response quality score
    if 'host_response_rate' in df.columns and 'host_acceptance_rate' in df.columns:
        df['response_quality_score'] = (df['host_response_rate'] + df['host_acceptance_rate']) / 2
        df['response_quality_score'] = df['response_quality_score'].fillna(df['response_quality_score'].median())
    print("✓ Created 'response_quality_score'")

    
    # 6. Review recency score
    if 'last_review' in df.columns:
        df['last_review'] = pd.to_datetime(df['last_review'], errors='coerce')
        reference_date = df['last_review'].max()
        df['days_since_last_review'] = (reference_date - df['last_review']).dt.days
        df['days_since_last_review'] = df['days_since_last_review'].fillna(9999)
        df['review_recency_score'] = 1 / (1 + df['days_since_last_review'] / 365)
        print("✓ Created 'review_recency_score'")
    
    # 7. Distance from city center (Geneva) and otehr landmarks
    city_center_lat = 46.2044
    city_center_lon = 6.1432
    
    if 'latitude' in df.columns and 'longitude' in df.columns:
        df['dist_from_center_km'] = haversine_distance(
            df['latitude'], df['longitude'],
            city_center_lat, city_center_lon
        )
        print("✓ Created 'dist_from_center_km'")


    # Define landmark coordinates (Geneva, Switzerland)
    landmarks = {
        "jet_d_eau": (46.2074, 6.1550),
        "un_geneva": (46.2260, 6.1400),
        "airport": (46.2381, 6.1089),
        "lake_center": (46.2120, 6.1500),
        "old_town": (46.2017, 6.1478),
        "train_station": (46.2102, 6.1423),  # Gare Cornavin
        "palais_des_nations": (46.2266, 6.1389)  # UN Headquarters

    }

    # Create distance features
    if 'latitude' in df.columns and 'longitude' in df.columns:
        for name, (lat, lon) in landmarks.items():
            df[f"dist_to_{name}_km"] = haversine_distance(
                df['latitude'], df['longitude'], lat, lon
            )
        print("✓ Created distance features to major landmarks:")
        print("   → Jet d’Eau, UN, Airport, Lake, Old Town")

    
    # 8. Amenity richness categories
    if 'amenities_count' in df.columns:
        df['amenity_richness'] = pd.cut(
            df['amenities_count'],
            bins=[0, 20, 40, 100],
            labels=['basic', 'moderate', 'luxury'],
            include_lowest=True
        )
        print("✓ Created 'amenity_richness'")
    
    # 9. High-demand property type indicator
    common_types = ['Entire rental unit', 'Entire condo', 'Entire home', 
                    'Private room in rental unit', 'Entire apartment']
    if 'property_type' in df.columns:
        df['is_common_property_type'] = df['property_type'].isin(common_types).astype(int)
        print("✓ Created 'is_common_property_type'")

    # 12. Minimum nights flexibility
    if 'minimum_nights' in df.columns:
        df['flexible_booking'] = (df['minimum_nights'] <= 3).astype(int)
        df['min_nights_log'] = np.log1p(df['minimum_nights'])
        print("✓ Created 'flexible_booking' and 'min_nights_log'")
    
    print(f"\n✓ Feature engineering complete!")
    print(f"  Dataset now has {df.shape[1]} columns")
    
    return df


def create_advanced_features(df):
    # 1. Size categories
    if 'accommodates' in df.columns:
        df['size_category'] = pd.cut(
            df['accommodates'],
            bins=[0, 2, 4, 6, 20],
            labels=['studio', 'small', 'medium', 'large']
        )
        print("✓ Created 'size_category'")
    
    # 2. Luxury indicator (multiple criteria)
    if 'bathrooms_num' in df.columns and 'bedrooms' in df.columns and 'accommodates' in df.columns:
        df['is_luxury'] = (
            (df['bathrooms_num'] / df['bedrooms'].replace(0, 1) > 1) & 
            (df['accommodates'] >= 4)
        ).astype(int)
        print("✓ Created 'is_luxury'")
    
    
    # 5. Host quality tier
    if 'is_superhost' in df.columns and 'response_quality_score' in df.columns:
        df['host_quality_tier'] = (
            df['is_superhost'].astype(int) * 2 + 
            (df['response_quality_score'] > 0.9).astype(int)
        )
        print("✓ Created 'host_quality_tier'")
    
    # 6. Space per guest
    if 'bedrooms' in df.columns and 'accommodates' in df.columns:
        df['space_per_guest'] = df['bedrooms'] / df['accommodates'].replace(0, 1)
        print("✓ Created 'space_per_guest'")
    
    print(f"✓ Advanced features created!")
    print(f"  Dataset now has {df.shape[1]} columns")
    
    return df

def add_curated_amenity_features(df):
    if 'amenities_list' not in df.columns:
        print("⚠️  No 'amenities_list' column found – skipping curated amenity features.")
        return df

    def has_any(amenities, keywords):
        return any(k.lower() in a.lower() for a in amenities for k in keywords)

    df["amenity_ac"] = df["amenities_list"].apply(lambda x: has_any(x, [
        "Air conditioning", "Portable air conditioning", "Window AC",
        "Central air", "Cooling", "Fan"
    ]))

    df["amenity_parking_free"] = df["amenities_list"].apply(lambda x: has_any(x, [
        "Free parking", "Free driveway parking", "Free street parking",
        "Free parking garage"
    ]))

    df["amenity_parking_paid"] = df["amenities_list"].apply(lambda x: has_any(x, [
        "Paid parking", "Paid street parking", "Paid parking garage"
    ]))

    df["amenity_balcony"] = df["amenities_list"].apply(lambda x: has_any(x, [
        "Balcony", "Patio", "Terrace", "Outdoor dining area",
        "Outdoor furniture", "Backyard"
    ]))

    df["amenity_waterfront"] = df["amenities_list"].apply(lambda x: has_any(x, [
        "Waterfront", "Lake access", "Beach access", "Harbor view", "Lake view"
    ]))

    df["amenity_tv"] = df["amenities_list"].apply(lambda x: has_any(x, [
        "TV", "HDTV", "Netflix", "Apple TV", "Chromecast", "Cable", "Sound system"
    ]))

    df["amenity_workspace"] = df["amenities_list"].apply(lambda x: has_any(x, [
        "Dedicated workspace", "Desk", "Workstation", "Office"
    ]))

    df["amenity_elevator"] = df["amenities_list"].apply(lambda x: has_any(x, [
        "Elevator", "Lift"
    ]))

    df["amenity_dishwasher"] = df["amenities_list"].apply(lambda x: has_any(x, [
        "Dishwasher"
    ]))

    df["amenity_pets"] = df["amenities_list"].apply(lambda x: has_any(x, [
        "Pets allowed", "Pet friendly"
    ]))

    df["amenity_pool_gym_spa"] = df["amenities_list"].apply(lambda x: has_any(x, [
        "Pool", "Hot tub", "Sauna", "Gym", "Fitness", "Jacuzzi", "Spa"
    ]))
    
    # Convert ONLY the boolean amenity columns to int (0/1)
    # Filter to get only columns that start with 'amenity_' AND are boolean type
    amenity_cols = [col for col in df.columns 
                    if col.startswith('amenity_') 
                    and df[col].dtype == 'bool']  # ← THIS IS THE FIX
    
    for col in amenity_cols:
        df[col] = df[col].astype(int)
    
    print(f"✓ Created {len(amenity_cols)} curated amenity features")
    
    return df


def engineer_all_features(df, include_advanced=False):

    print("\n" + "="*60)
    print("FEATURE ENGINEERING PIPELINE")
    print("="*60)
    print(f"Starting with {df.shape[1]} columns")
    
    # Step 1: Parse amenities
    df = add_amenities_count(df)
    
    # Step 2: Basic features
    df = create_basic_features(df)
    
    # Step 3: Enhanced features
    df = create_enhanced_features(df)
    
    # Step 4: Advanced features (optional)
    if include_advanced:
        df = create_advanced_features(df)

    # Step 5: Curated amenity features
    df = add_curated_amenity_features(df)
    
    return df

# END OF REVIEW_1_2.PY
# ------------ running full pipeline below ------------

RAW_PATH = "/files/cap_H_P/data/raw/listings.csv"
PROCESSED_DIR = "/files/cap_H_P/data/processed"

def run_full_pipeline(
    raw_path=RAW_PATH,
    processed_dir=PROCESSED_DIR,
    include_advanced=True
):
    # Make sure output directory exists
    os.makedirs(processed_dir, exist_ok=True)

    print("\n" + "="*60)
    print("STEP 1: LOAD & BASIC CLEANING")
    print("="*60)
    df = load_and_clean_data(raw_path)

    print("\n" + "="*60)
    print("STEP 2: HANDLE MISSING VALUES")
    print("="*60)
    df = handle_missing_values(df)

    print("\n" + "="*60)
    print("STEP 3: REMOVE OUTLIERS")
    print("="*60)
    optimized_path = os.path.join(processed_dir, "listings_optimized.csv")
    df = optimize_data_before_training(df, output_path=optimized_path)

    print("\n" + "="*60)
    print("STEP 4: FEATURE ENGINEERING")
    print("="*60)
    df = engineer_all_features(df, include_advanced=include_advanced)

    # Final output file
    final_output_path = os.path.join(processed_dir, "listings_final_with_features.csv")
    df.to_csv(final_output_path, index=False)

    print(f"\n✓ Attempted save to: {final_output_path}")
    print(f"✓ File exists after save? {os.path.exists(final_output_path)}")
    if os.path.exists(final_output_path):
        print(f"✓ File size (bytes): {os.path.getsize(final_output_path)}")

    print("\n" + "="*60)
    print("PIPELINE COMPLETE")
    print("="*60)
    print(f"✓ Final dataset shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"✓ Final file saved to: {final_output_path}")

    return df


if __name__ == "__main__":
    df_final = run_full_pipeline()
