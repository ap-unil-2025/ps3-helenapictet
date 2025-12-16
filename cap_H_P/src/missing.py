import pandas as pd
import numpy as np

def handle_missing_values(df):
    """Handle missing values in the cleaned dataset"""
    
    print("="*60)
    print("HANDLING MISSING VALUES")
    print("="*60)
    
    initial_rows = len(df)
    print(f"\nStarting with {initial_rows} rows")
    
    # 1. Simple imputation for numeric features with few missing values
    print("\n1. Filling numeric features with median...")
    numeric_fill = ['bedrooms', 'beds', 'bathrooms_num']
    for col in numeric_fill:
        if col in df.columns:
            median_val = df[col].median()
            missing_count = df[col].isnull().sum()
            df[col].fillna(median_val, inplace=True)
            print(f"   {col}: filled {missing_count} with median ({median_val})")
    
    # 2. Host response/acceptance rates - fill with median
    print("\n2. Filling host rates with median...")
    rate_cols = ['host_response_rate', 'host_acceptance_rate']
    for col in rate_cols:
        if col in df.columns:
            median_val = df[col].median()
            missing_count = df[col].isnull().sum()
            df[col].fillna(median_val, inplace=True)
            print(f"   {col}: filled {missing_count} with median ({median_val:.2f})")
    
    # 3. Host superhost - fill with 0 (not superhost)
    print("\n3. Filling host_is_superhost with 0 (not superhost)...")
    if 'host_is_superhost' in df.columns:
        missing_count = df['host_is_superhost'].isnull().sum()
        df['host_is_superhost'].fillna(0, inplace=True)
        print(f"   Filled {missing_count} missing values")
    
    # 4. Review scores - TWO OPTIONS:
    print("\n4. Handling review scores (451 missing = listings with no reviews)...")
    print("   Option A: Fill with median (assumes average quality)")
    print("   Option B: Create 'has_reviews' flag + fill with 0")
    print("   → Using Option B (more informative)")
    
    # Create a flag for whether listing has reviews
    review_cols = ['review_scores_rating', 'review_scores_accuracy', 
                   'review_scores_cleanliness', 'review_scores_checkin',
                   'review_scores_communication', 'review_scores_location',
                   'review_scores_value', 'reviews_per_month']
    
    df['has_reviews'] = df['review_scores_rating'].notna().astype(int)
    print(f"   Created 'has_reviews' flag: {df['has_reviews'].sum()} with reviews, {len(df) - df['has_reviews'].sum()} without")
    
    # Fill review scores with 0 for listings without reviews
    for col in review_cols:
        if col in df.columns:
            df[col].fillna(0, inplace=True)
    
    # 5. Check for any remaining missing values
    print("\n5. Checking for remaining missing values...")
    remaining_missing = df.isnull().sum()
    remaining_missing = remaining_missing[remaining_missing > 0]
    
    if len(remaining_missing) > 0:
        print("   WARNING: Still have missing values:")
        for col, count in remaining_missing.items():
            print(f"      {col}: {count}")
    else:
        print("   ✓ No missing values remaining!")
    
    print(f"\nFinal dataset: {len(df)} rows, {len(df.columns)} columns")
    
    return df


if __name__ == "__main__":
    # Load the cleaned data
    df = pd.read_csv("/files/capstone_Helena_Pictet/data/processed/listings_clean.csv")
    
    print(f"Loaded cleaned data: {len(df)} rows, {len(df.columns)} columns")
    
    # Handle missing values
    df_complete = handle_missing_values(df)
    
    # Save the complete dataset
    df_complete.to_csv("/files/capstone_Helena_Pictet/data/processed/listings_complete.csv", index=False)
    print("\n✓ Complete data saved to: /files/capstone_Helena_Pictet/data/processed/listings_complete.csv")
    
    # Show final summary
    print("\n" + "="*60)
    print("FINAL DATASET SUMMARY")
    print("="*60)
    print(f"Rows: {len(df_complete)}")
    print(f"Columns: {len(df_complete.columns)}")
    print(f"\nColumn list:")
    for i, col in enumerate(df_complete.columns, 1):
        print(f"  {i}. {col}")
    
    print(f"\nPrice statistics:")
    print(df_complete['price'].describe())


