import pandas as pd
import numpy as np
import json

df = pd.read_csv("/files/capstone_Helena_Pictet/data/processed/listings_complete_optimized.csv")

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
    """
    Create advanced engineered features
    """
    print("\n" + "="*60)
    print("ENHANCED FEATURE ENGINEERING")
    print("="*60)
    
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
        df['is_superhost'] = (df['host_is_superhost'] == 't').astype(int)
        print("✓ Created 'is_superhost'")
    
    # 5. Response quality score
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
    
    # 10. Review quality indicator
    if 'number_of_reviews' in df.columns and 'reviews_per_month' in df.columns:
        df['has_regular_reviews'] = (
            (df['number_of_reviews'] > 5) & 
            (df['reviews_per_month'] > 0.5)
        ).astype(int)
        print("✓ Created 'has_regular_reviews'")
    
    # 11. Instant bookable indicator
    if 'instant_bookable' in df.columns:
        df['is_instant_bookable'] = (df['instant_bookable'] == 't').astype(int)
        print("✓ Created 'is_instant_bookable'")
    
    # 12. Minimum nights flexibility
    if 'minimum_nights' in df.columns:
        df['flexible_booking'] = (df['minimum_nights'] <= 3).astype(int)
        df['min_nights_log'] = np.log1p(df['minimum_nights'])
        print("✓ Created 'flexible_booking' and 'min_nights_log'")
    
    print(f"\n✓ Feature engineering complete!")
    print(f"  Dataset now has {df.shape[1]} columns")
    
    return df


def create_advanced_features(df):
    """
    Create additional advanced features for better predictions
    (Optional - can be turned on/off)
    """
    print("\n" + "="*60)
    print("ADVANCED FEATURE ENGINEERING")
    print("="*60)
    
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
    
    # 3. Premium location indicator
    if 'review_scores_location' in df.columns:
        df['premium_location'] = (df['review_scores_location'] > 9.5).astype(int)
        print("✓ Created 'premium_location'")
    
    # 4. Overall quality score (average of all review scores)
    review_cols = [col for col in df.columns if 'review_scores_' in col]
    if len(review_cols) > 0:
        df['overall_quality'] = df[review_cols].mean(axis=1)
        print("✓ Created 'overall_quality'")
    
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

    
    print("\n" + "="*60)
    print(f"✅ FEATURE ENGINEERING COMPLETE")
    print(f"   Final dataset: {df.shape[1]} columns")
    print("="*60)
    
    return df

df_clean = engineer_all_features(df)

df_clean.to_csv("/files/capstone_Helena_Pictet/data/processed/listings_features.csv", index=False)

 
