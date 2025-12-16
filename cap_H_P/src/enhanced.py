# Deleting extreme outliers from the dataset to improve model training
# Firstly, will remove price outliers using the IQR method.
# Then, will check for other feature outliers (e.g., accommodates, bedrooms) and remove extreme cases.

import pandas as pd
import os

def optimize_data_before_training():

    # Load data
    print("\nLoading data...")
    df = pd.read_csv("/files/capstone_Helena_Pictet/data/processed/listings_complete.csv")
    print(f"✓ Loaded {len(df)} rows")
    
    # 1. REMOVE PRICE OUTLIERS 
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
    
    # Method 1: IQR 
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
    
    # Remove outliers
    df_clean = df[(df['price'] >= max(0, lower_bound)) & (df['price'] <= upper_bound)]
    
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
    
    # 3. SAVE CLEANED DATA
    print("\n" + "="*60)
    print("SAVING CLEANED DATA")
    print("="*60)
    
    # Define output path
    output_path = "/files/capstone_Helena_Pictet/data/processed/listings_complete_optimized.csv"
    
    # Delete old file if it exists
    if os.path.exists(output_path):
        os.remove(output_path)
        print(f"🗑️  Deleted old file: {output_path}")
    
    # Save new cleaned data
    df_clean.to_csv(output_path, index=False)
    
    print(f"✓ Saved cleaned data: {output_path}")
    print(f"✓ Final dataset: {len(df_clean)} rows ({len(df_clean.columns)} columns)")
    print(f"\n💡 Total outliers removed: {original_size - len(df_clean)} ({(original_size - len(df_clean))/original_size*100:.1f}%)")
    
    return df_clean


if __name__ == "__main__":
    df_optimized = optimize_data_before_training()
    print("\n Optimization complete!")