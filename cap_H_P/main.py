"""
Airbnb Price Prediction with Sentiment Analysis
Main Pipeline Script

This script runs all pipeline steps in order:
1. review_1_2.py - Review data preparation & feature engineering
2. data_prep_sent_1_2.py - Listing data cleaning (sentiment-ready)
3. train_model_1_2.py - Baseline model training  
4. sentiment_1_2.py - Sentiment analysis & enhanced model
5. visu_1_2.py - Results visualization

All scripts are in: /files/cap_H_P/src/
"""

import os
import sys
from datetime import datetime

# Project paths
PROJECT_ROOT = "/files/cap_H_P"
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
DATA_RAW = os.path.join(PROJECT_ROOT, "data/raw")
DATA_PROCESSED = os.path.join(PROJECT_ROOT, "data/processed")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")

# Ensure all directories exist
for directory in [DATA_PROCESSED, RESULTS_DIR, MODELS_DIR]:
    os.makedirs(directory, exist_ok=True)

# Add src to path
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)


def print_header(title):
    """Print a formatted section header"""
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def run_script(step_num, script_name, description):
    """Run a single pipeline script and handle errors"""
    print_header(f"STEP {step_num}: {description}")
    print(f"Running {script_name}...")
    
    script_path = os.path.join(SRC_DIR, script_name)
    if not os.path.exists(script_path):
        print(f" Error: {script_name} not found at {script_path}")
        return False
    
    try:
        if script_name == "review_1_2.py":
            # Review data preparation & feature engineering
            import review_1_2
            if hasattr(review_1_2, 'main'):
                review_1_2.main()
            else:
                print("  review_1_2.py has no main() function, running as module")
                exec(open(script_path).read(), {'__name__': '__main__'})
        
        elif script_name == "data_prep_sent_1_2.py":
            # Listing data cleaning (sentiment-ready)
            # FIXED: Function name is load_and_clean_data_sent, not load_and_clean_data
            try:
                from data_prep_sent_1_2 import load_and_clean_data_sent
                df = load_and_clean_data_sent(os.path.join(DATA_RAW, "listings.csv"))
            except ImportError:
                # Fallback: try without _sent suffix
                from data_prep_sent_1_2 import load_and_clean_data
                df = load_and_clean_data(os.path.join(DATA_RAW, "listings.csv"))
            
            output_path = os.path.join(DATA_PROCESSED, "listings_clean_sent_1_2.csv")
            df.to_csv(output_path, index=False)
            print(f"✓ Saved cleaned data to: {output_path}")
        
        elif script_name == "train_model_1_2.py":
            # Baseline model training
            import train_model_1_2
            if hasattr(train_model_1_2, 'main'):
                train_model_1_2.main()
            else:
                print("  train_model_1_2.py has no main() function")
                print("Running train_model.py instead...")
                from train_model import main as train_main
                train_main()
        
        elif script_name == "sentiment_1_2.py":
            # Sentiment analysis and model comparison
            from sentiment_1_2 import train_and_compare
            train_and_compare()
        
        elif script_name == "visu_1_2.py":
            # Visualization generation
            from visu_1_2 import main as visu_main
            visu_main()
        
        print(f" {script_name} completed successfully!")
        return True
    
    except Exception as e:
        print(f" Error running {script_name}: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run the complete pipeline"""
    start_time = datetime.now()
    
    print_header("AIRBNB PRICE PREDICTION PIPELINE")
    print(f"Started at: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Scripts directory: {SRC_DIR}")
    
    # Check if raw data exists
    listings_path = os.path.join(DATA_RAW, "listings.csv")
    reviews_path = os.path.join(DATA_RAW, "reviews.csv")
    
    if not os.path.exists(listings_path):
        print(f"\n Error: listings.csv not found at {listings_path}")
        return
    
    if not os.path.exists(reviews_path):
        print(f"\n Error: reviews.csv not found at {reviews_path}")
        return
    
    print(f"\n Raw data files found:")
    print(f"   - {listings_path}")
    print(f"   - {reviews_path}")
    
    # Define pipeline steps
    pipeline_steps = [
        (1, "review_1_2.py", "Review Data Preparation & Feature Engineering"),
        (2, "data_prep_sent_1_2.py", "Listing Data Cleaning (Sentiment-Ready)"),
        (3, "train_model_1_2.py", "Baseline Model Training"),
        (4, "sentiment_1_2.py", "Sentiment Analysis & Model Comparison"),
        (5, "visu_1_2.py", "Results Visualization"),
    ]
    
    # Run each step
    results = {}
    for step_num, script, description in pipeline_steps:
        success = run_script(step_num, script, description)
        results[script] = success
        
        if not success:
            print(f"\n  Pipeline stopped at {script}")
            print("Fix the error and re-run the pipeline")
            break
    
    # Summary
    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()
    
    print_header("PIPELINE SUMMARY")
    print(f"\nCompleted at: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Total duration: {duration:.1f} seconds ({duration/60:.1f} minutes)")
    
    print("\nStep Results:")
    for script, success in results.items():
        status = " Success" if success else " Failed"
        print(f"  {status} - {script}")
    
    # Check outputs if all steps succeeded
    if all(results.values()):
        print("\n" + "=" * 70)
        print(" PIPELINE COMPLETED SUCCESSFULLY!")
        print("=" * 70)
        
        print("\nGenerated Files:")
        
        # Processed data
        print("\n Processed Data:")
        processed_files = [
            "listings_optimized.csv",
            "listings_final_with_features.csv",
            "listings_clean_sent_1_2.csv",
            "sentiment_features.csv"
        ]
        for file in processed_files:
            path = os.path.join(DATA_PROCESSED, file)
            if os.path.exists(path):
                size = os.path.getsize(path) / 1024
                print(f"   ✓ {file} ({size:.1f} KB)")
        
        # Models
        print("\n Models:")
        model_files = [
            "price_model_baseline.pkl",
            "price_model_with_sentiment.pkl",
            "label_encoders.pkl",
            "feature_columns.pkl"
        ]
        for file in model_files:
            path = os.path.join(MODELS_DIR, file)
            if os.path.exists(path):
                size = os.path.getsize(path) / 1024
                print(f"   ✓ {file} ({size:.1f} KB)")
        
        # Results
        print("\n Results:")
        result_files = [
            "sentiment_model_comparison.csv",
            "model_comparison.png",
            "feature_importance.png",
            "sentiment_distribution.png",
            "sentiment_features_selected.png",
            "metrics_table.png",
            "summary_dashboard.png"
        ]
        for file in result_files:
            path = os.path.join(RESULTS_DIR, file)
            if os.path.exists(path):
                size = os.path.getsize(path) / 1024
                print(f"   ✓ {file} ({size:.1f} KB)")

if __name__ == "__main__":
    main()