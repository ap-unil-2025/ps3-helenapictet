"""
Visualization script for sentiment analysis results
Creates publication-ready figures for the technical report
"""

import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

# ============================================================
# Output directory - Fixed for both script and interactive use
# ============================================================

# Try to get script directory, fall back to PROJECT_ROOT if in interactive mode
try:
    from pathlib import Path
    SCRIPT_DIR = Path(__file__).resolve().parent
    OUTPUT_DIR = (SCRIPT_DIR / ".." / "results").resolve()
except NameError:
    # Running in interactive mode (no __file__ available)
    OUTPUT_DIR = "/files/cap_H_P/results"
    OUTPUT_DIR = Path(OUTPUT_DIR)

# Create output directory
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Set style for publication-quality figures
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10

# ============================================================
# Your Results (from the pipeline output)
# ============================================================

baseline_mae = 25.58
enhanced_mae = 25.28
baseline_r2 = 0.4307
enhanced_r2 = 0.4428

# Feature importance from enhanced model (top 15)
feature_importance = {
    'property_type': 0.1201,
    'bedrooms': 0.0762,
    'room_type': 0.0738,
    'accommodates': 0.0683,
    'size_category': 0.0459,
    'space_per_guest': 0.0450,
    'beds': 0.0381,
    'dist_to_jet_d_eau_km': 0.0363,
    'bathroom_bedroom_ratio': 0.0317,
    'dist_to_lake_center_km': 0.0238,
    'bathrooms_num': 0.0224,
    'dist_to_old_town_km': 0.0218,
    'beds_per_person': 0.0210,
    'dist_to_airport_km': 0.0205,
    'review_intensity': 0.0203
}

# Sentiment distribution (from your output)
sentiment_dist = {
    'Positive': 54120,
    'Neutral': 21448,
    'Negative': 519
}

# Sentiment features that were selected
sentiment_features_selected = [
    'sentiment_std',
    'sentiment_min',
    'sentiment_max',
    'sentiment_subjectivity_mean',
    'review_count_sentiment',
    'sentiment_range',
    'sentiment_mean'
]


# ============================================================
# Figure 1: Model Performance Comparison
# ============================================================

def create_performance_comparison():
    """Side-by-side comparison of baseline vs enhanced model"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    models = ['Baseline', 'Enhanced\n(+Sentiment)']
    colors = ['#3498db', '#2ecc71']

    # MAE comparison
    mae_values = [baseline_mae, enhanced_mae]
    bars1 = axes[0].bar(models, mae_values, color=colors, alpha=0.8, edgecolor='black')
    axes[0].set_ylabel('Mean Absolute Error ($)', fontweight='bold')
    axes[0].set_title('Model Performance: MAE (Lower is Better)', fontweight='bold')
    axes[0].set_ylim(0, max(mae_values) * 1.2)
    axes[0].axhline(y=baseline_mae, color='red', linestyle='--', alpha=0.5, label='Baseline')

    # Add value labels on bars
    for bar, val in zip(bars1, mae_values):
        height = bar.get_height()
        axes[0].text(
            bar.get_x() + bar.get_width() / 2., height,
            f'${val:.2f}',
            ha='center', va='bottom', fontweight='bold', fontsize=11
        )

    # Add improvement annotation
    improvement = baseline_mae - enhanced_mae
    axes[0].text(
        0.5, max(mae_values) * 0.95,
        f'Improvement: ${improvement:.2f} ({improvement / baseline_mae * 100:.2f}%)',
        ha='center', fontsize=9,
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    )

    # R² comparison
    r2_values = [baseline_r2, enhanced_r2]
    bars2 = axes[1].bar(models, r2_values, color=colors, alpha=0.8, edgecolor='black')
    axes[1].set_ylabel('R² Score', fontweight='bold')
    axes[1].set_title('Model Performance: R² (Higher is Better)', fontweight='bold')
    axes[1].set_ylim(0, 1)
    axes[1].axhline(y=baseline_r2, color='red', linestyle='--', alpha=0.5, label='Baseline')

    # Add value labels on bars
    for bar, val in zip(bars2, r2_values):
        height = bar.get_height()
        axes[1].text(
            bar.get_x() + bar.get_width() / 2., height,
            f'{val:.4f}',
            ha='center', va='bottom', fontweight='bold', fontsize=11
        )

    # Add change annotation
    r2_change = enhanced_r2 - baseline_r2
    axes[1].text(
        0.5, 0.85,
        f'Change: {r2_change:.4f} ({r2_change / baseline_r2 * 100:.2f}%)',
        ha='center', fontsize=9,
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    )

    plt.tight_layout()
    outpath = OUTPUT_DIR / 'model_comparison.png'
    plt.savefig(outpath, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {outpath}")
    plt.close()


# ============================================================
# Figure 2: Feature Importance with Sentiment Highlighted
# ============================================================

def create_feature_importance():
    """Bar chart of top 15 features with sentiment highlighted"""
    fig, ax = plt.subplots(figsize=(10, 7))

    features = list(feature_importance.keys())
    importances = list(feature_importance.values())

    # Color sentiment feature differently
    colors = ['#e74c3c' if any(s in f for s in ['sentiment', 'review']) else '#3498db' for f in features]

    # Create horizontal bar chart
    y_pos = np.arange(len(features))
    bars = ax.barh(y_pos, importances, color=colors, alpha=0.8, edgecolor='black')

    ax.set_yticks(y_pos)
    ax.set_yticklabels(features)
    ax.invert_yaxis()  # Highest importance at top
    ax.set_xlabel('Feature Importance', fontweight='bold')
    ax.set_title(
        'Top 15 Most Important Features (Sentiment-Enhanced Model)',
        fontweight='bold', fontsize=13
    )

    # Add value labels
    for bar, val in zip(bars, importances):
        ax.text(
            val + 0.002, bar.get_y() + bar.get_height() / 2,
            f'{val:.4f}',
            ha='left', va='center', fontsize=9
        )

    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#3498db', label='Listing Features'),
        Patch(facecolor='#e74c3c', label='Review/Sentiment Features')
    ]
    ax.legend(handles=legend_elements, loc='lower right')

    plt.tight_layout()
    outpath = OUTPUT_DIR / 'feature_importance.png'
    plt.savefig(outpath, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {outpath}")
    plt.close()


# ============================================================
# Figure 3: Sentiment Distribution in Reviews
# ============================================================

def create_sentiment_distribution():
    """Pie chart showing sentiment distribution"""
    fig, ax = plt.subplots(figsize=(8, 6))

    labels = list(sentiment_dist.keys())
    sizes = list(sentiment_dist.values())
    colors = ['#2ecc71', '#95a5a6', '#e74c3c']  # Green, Gray, Red
    explode = (0.05, 0, 0)  # Emphasize positive

    # Create pie chart
    wedges, texts, autotexts = ax.pie(
        sizes, explode=explode, labels=labels,
        colors=colors, autopct='%1.1f%%',
        shadow=True, startangle=90
    )

    # Style percentage text
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontweight('bold')
        autotext.set_fontsize(12)

    # Add counts
    total = sum(sizes)
    for i, (label, size) in enumerate(zip(labels, sizes)):
        texts[i].set_text(f'{label}\n({size:,} reviews)')
        texts[i].set_fontsize(10)
        texts[i].set_fontweight('bold')

    ax.set_title(
        'Sentiment Distribution in Guest Reviews\n(76,108 total reviews)',
        fontweight='bold', fontsize=13
    )

    plt.tight_layout()
    outpath = OUTPUT_DIR / 'sentiment_distribution.png'
    plt.savefig(outpath, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {outpath}")
    plt.close()


# ============================================================
# Figure 4: Sentiment Features Selected
# ============================================================

def create_sentiment_features_chart():
    """Bar chart showing which sentiment features were selected"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    features = sentiment_features_selected
    y_pos = np.arange(len(features))
    
    # All green since they were all selected
    colors = ['#2ecc71'] * len(features)
    
    bars = ax.barh(y_pos, [1]*len(features), color=colors, alpha=0.8, edgecolor='black')
    ax.set_yticks(y_pos)
    ax.set_yticklabels(features)
    ax.invert_yaxis()
    ax.set_xlabel('Selected', fontweight='bold')
    ax.set_title(
        'Sentiment Features Selected by Model (7 out of 7)',
        fontweight='bold', fontsize=13
    )
    ax.set_xlim(0, 1.2)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Not Selected', 'Selected'])
    
    # Add checkmarks
    for i, bar in enumerate(bars):
        ax.text(
            0.5, bar.get_y() + bar.get_height() / 2,
            '✓',
            ha='center', va='center', fontsize=16, fontweight='bold', color='white'
        )
    
    plt.tight_layout()
    outpath = OUTPUT_DIR / 'sentiment_features_selected.png'
    plt.savefig(outpath, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {outpath}")
    plt.close()


# ============================================================
# Figure 5: Summary Metrics Table
# ============================================================

def create_metrics_table():
    """Create a clean table of all metrics"""
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.axis('off')

    # Data for table
    metrics_data = [
        ['Metric', 'Baseline Model', 'Enhanced Model', 'Change', 'Interpretation'],
        ['Test MAE', f'${baseline_mae:.2f}', f'${enhanced_mae:.2f}',
         f'-${baseline_mae - enhanced_mae:.2f}', '✓ Improved'],
        ['Test R²', f'{baseline_r2:.4f}', f'{enhanced_r2:.4f}',
         f'+{enhanced_r2 - baseline_r2:.4f}', '✓ Improved'],
        ['Training Samples', '1,486', '1,486', '—', 'Same split'],
        ['Test Samples', '372', '372', '—', 'Same split'],
        ['Features Used', '45', '45 (incl. 7 sentiment)', '+7', 'Added sentiment'],
        ['Best Algorithm', 'Random Forest', 'Gradient Boosting', '—', 'Algorithm switch'],
        ['Listings w/ Reviews', '—', '1,442 (77.6%)', '—', 'Good coverage']
    ]

    # Create table
    table = ax.table(
        cellText=metrics_data,
        cellLoc='left',
        loc='center',
        colWidths=[0.2, 0.2, 0.25, 0.15, 0.2]
    )

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)

    # Style header row
    for i in range(5):
        cell = table[(0, i)]
        cell.set_facecolor('#3498db')
        cell.set_text_props(weight='bold', color='white')

    # Alternate row colors
    for i in range(1, len(metrics_data)):
        for j in range(5):
            cell = table[(i, j)]
            if i % 2 == 0:
                cell.set_facecolor('#ecf0f1')

    plt.title(
        'Model Performance Comparison: Baseline vs Sentiment-Enhanced',
        fontweight='bold', fontsize=14, pad=20
    )

    plt.tight_layout()
    outpath = OUTPUT_DIR / 'metrics_table.png'
    plt.savefig(outpath, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {outpath}")
    plt.close()


# ============================================================
# Figure 6: Combined Summary Dashboard
# ============================================================

def create_summary_dashboard():
    """Create a comprehensive 2x2 dashboard"""
    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)

    # Top Left: MAE Comparison
    ax1 = fig.add_subplot(gs[0, 0])
    models = ['Baseline', 'Enhanced']
    mae_values = [baseline_mae, enhanced_mae]
    bars = ax1.bar(models, mae_values, color=['#3498db', '#2ecc71'], alpha=0.8, edgecolor='black')
    ax1.set_ylabel('Mean Absolute Error ($)', fontweight='bold')
    ax1.set_title('A. Model Accuracy (MAE)', fontweight='bold', loc='left')
    for bar, val in zip(bars, mae_values):
        ax1.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                 f'${val:.2f}', ha='center', va='bottom', fontweight='bold')

    # Top Right: R² Comparison
    ax2 = fig.add_subplot(gs[0, 1])
    r2_values = [baseline_r2, enhanced_r2]
    bars = ax2.bar(models, r2_values, color=['#3498db', '#2ecc71'], alpha=0.8, edgecolor='black')
    ax2.set_ylabel('R² Score', fontweight='bold')
    ax2.set_title('B. Model Fit (R²)', fontweight='bold', loc='left')
    ax2.set_ylim(0, 1)
    for bar, val in zip(bars, r2_values):
        ax2.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                 f'{val:.4f}', ha='center', va='bottom', fontweight='bold')

    # Bottom Left: Sentiment Distribution
    ax3 = fig.add_subplot(gs[1, 0])
    labels = list(sentiment_dist.keys())
    sizes = list(sentiment_dist.values())
    colors_pie = ['#2ecc71', '#95a5a6', '#e74c3c']
    wedges, texts, autotexts = ax3.pie(sizes, labels=labels, colors=colors_pie,
                                       autopct='%1.1f%%', startangle=90)
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontweight('bold')
    ax3.set_title('C. Sentiment Distribution', fontweight='bold', loc='left')

    # Bottom Right: Top Features
    ax4 = fig.add_subplot(gs[1, 1])
    top_features = list(feature_importance.keys())[:8]
    top_importances = list(feature_importance.values())[:8]
    colors_feat = ['#e74c3c' if 'review' in f else '#3498db' for f in top_features]
    y_pos = np.arange(len(top_features))
    ax4.barh(y_pos, top_importances, color=colors_feat, alpha=0.8, edgecolor='black')
    ax4.set_yticks(y_pos)
    ax4.set_yticklabels(top_features, fontsize=9)
    ax4.invert_yaxis()
    ax4.set_xlabel('Importance', fontweight='bold')
    ax4.set_title('D. Top 8 Features (Enhanced Model)', fontweight='bold', loc='left')

    # Overall title
    fig.suptitle('Sentiment Analysis Impact on Airbnb Price Prediction',
                 fontsize=16, fontweight='bold', y=0.98)

    outpath = OUTPUT_DIR / 'summary_dashboard.png'
    plt.savefig(outpath, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {outpath}")
    plt.close()


# ============================================================
# Main execution function
# ============================================================

def main():
    """Main function to generate all visualizations"""
    print("\n" + "="*60)
    print("GENERATING VISUALIZATIONS FOR REPORT")
    print("="*60)
    print(f"\nOutput folder: {OUTPUT_DIR}")

    print("\n1. Creating model performance comparison...")
    create_performance_comparison()

    print("\n2. Creating feature importance chart...")
    create_feature_importance()

    print("\n3. Creating sentiment distribution...")
    create_sentiment_distribution()

    print("\n4. Creating sentiment features chart...")
    create_sentiment_features_chart()

    print("\n5. Creating metrics table...")
    create_metrics_table()

    print("\n6. Creating summary dashboard...")
    create_summary_dashboard()

    print("\n" + "="*60)
    print(" ALL VISUALIZATIONS COMPLETE!")
    print("="*60)

    print("\nGenerated files in:")
    print(f"  {OUTPUT_DIR}")
    print("  - model_comparison.png")
    print("  - feature_importance.png")
    print("  - sentiment_distribution.png")
    print("  - sentiment_features_selected.png")
    print("  - metrics_table.png")
    print("  - summary_dashboard.png")
    print("\nUse these in your technical report!")


# ============================================================
# Run when executed as script
# ============================================================

if __name__ == "__main__":
    main()

