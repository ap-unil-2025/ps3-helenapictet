import pandas as pd
import numpy as np

def load_and_clean_data_sent(filepath):
    """Load and clean Airbnb data for sentiment analysis"""
    df = pd.read_csv(filepath)
    print(f"Starting with {len(df)} rows and {len(df.columns)} columns")
    
    # Drop unnecessary columns (keep 'id' for merging sentiment scores back later)
    # IMPORTANT: We do NOT drop text columns needed for sentiment: 'name', 'description', 
    # 'neighborhood_overview', 'host_about', 'host_name'
    drop_cols = ['listing_url', 'scrape_id', 'last_scraped', 'picture_url',
                 'host_url', 'host_thumbnail_url', 'host_picture_url',
                 'host_neighbourhood', 'host_verifications', 'neighbourhood_group_cleansed',
                 'calendar_updated', 'source', 
                 'host_id', 'host_location',
                 'neighbourhood', 'bathrooms', 'host_response_time',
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

# Usage
if __name__ == "__main__":
    df_clean = load_and_clean_data_sent("/files/cap_H_P/data/raw/listings.csv")
    
    # Save cleaned data
    try:
        df_clean.to_csv("/files/cap_H_P/data/processed/listings_clean_sent_1_2.csv", index=False)
        print("\n✓ Cleaned data saved!")
    except Exception as e:
        print(f"Error saving file: {e}")