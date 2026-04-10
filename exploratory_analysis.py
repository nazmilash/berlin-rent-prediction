"""
Exploratory Data Analysis for Rent Prediction Dataset
Analyzes the Campus WM cities dataset to understand distributions, correlations, and missing values.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Configuration
DATA_PATH = "CampusFile_WM_cities_class.csv"
SAMPLE_SIZE = 100000
RANDOM_SEED = 42

def load_data(sample_size=SAMPLE_SIZE):
    """Load and sample the dataset."""
    print(f"Loading data from {DATA_PATH}...")
    
    # Read first to get total rows
    df = pd.read_csv(DATA_PATH, nrows=1)
    total_rows = sum(1 for _ in open(DATA_PATH)) - 1  # -1 for header
    
    print(f"Total rows in dataset: {total_rows:,}")
    
    # Sample the data
    skip_idx = np.random.RandomState(RANDOM_SEED).choice(
        range(1, total_rows + 1), 
        size=total_rows - sample_size, 
        replace=False
    )
    
    print(f"Loading random sample of {sample_size:,} rows...")
    df = pd.read_csv(DATA_PATH, skiprows=skip_idx)
    
    print(f"Loaded {len(df):,} rows with {len(df.columns)} columns")
    return df

def analyze_target_variable(df):
    """Analyze the target variable (mietekalt - cold rent)."""
    print("\n" + "="*60)
    print("TARGET VARIABLE ANALYSIS: mietekalt (Cold Rent)")
    print("="*60)
    
    print(f"\nBasic Statistics:")
    print(df['mietekalt'].describe())
    
    print(f"\nMissing values: {df['mietekalt'].isna().sum()}")
    print(f"Zero values: {(df['mietekalt'] == 0).sum()}")
    print(f"Negative values: {(df['mietekalt'] < 0).sum()}")
    
    # Plot distribution
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Histogram
    axes[0].hist(df['mietekalt'], bins=50, edgecolor='black', alpha=0.7)
    axes[0].set_xlabel('Cold Rent (€)')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('Distribution of Cold Rent')
    axes[0].axvline(df['mietekalt'].median(), color='red', linestyle='--', 
                    label=f'Median: €{df["mietekalt"].median():.2f}')
    axes[0].legend()
    
    # Box plot
    axes[1].boxplot(df['mietekalt'])
    axes[1].set_ylabel('Cold Rent (€)')
    axes[1].set_title('Box Plot of Cold Rent')
    
    plt.tight_layout()
    plt.savefig('rent_distribution.png', dpi=300, bbox_inches='tight')
    print("\nSaved: rent_distribution.png")
    plt.close()

def analyze_missing_values(df):
    """Analyze missing value patterns."""
    print("\n" + "="*60)
    print("MISSING VALUE ANALYSIS")
    print("="*60)
    
    # Missing value codes from the dataset
    missing_codes = [-9, -7, -8, -11]
    
    missing_stats = []
    for col in df.columns:
        total_missing = df[col].isna().sum()
        coded_missing = sum((df[col] == code).sum() for code in missing_codes)
        total_with_codes = total_missing + coded_missing
        pct = (total_with_codes / len(df)) * 100
        
        if total_with_codes > 0:
            missing_stats.append({
                'Column': col,
                'NA_Count': total_missing,
                'Coded_Missing': coded_missing,
                'Total_Missing': total_with_codes,
                'Percentage': pct
            })
    
    missing_df = pd.DataFrame(missing_stats).sort_values('Percentage', ascending=False)
    print(f"\nColumns with missing values (top 20):")
    print(missing_df.head(20).to_string(index=False))
    
    # Visualization
    if len(missing_df) > 0:
        top_missing = missing_df.head(15)
        plt.figure(figsize=(12, 6))
        plt.barh(top_missing['Column'], top_missing['Percentage'])
        plt.xlabel('Percentage Missing (%)')
        plt.title('Top 15 Columns by Missing Data Percentage')
        plt.tight_layout()
        plt.savefig('missing_values.png', dpi=300, bbox_inches='tight')
        print("\nSaved: missing_values.png")
        plt.close()

def analyze_numeric_features(df):
    """Analyze numeric features and their correlation with rent."""
    print("\n" + "="*60)
    print("NUMERIC FEATURES CORRELATION ANALYSIS")
    print("="*60)
    
    # Select numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    # Remove target and ID columns
    id_cols = ['obid', 'plz', 'blid', 'gid2019', 'kid2019', 'spell']
    feature_cols = [col for col in numeric_cols if col not in id_cols + ['mietekalt']]
    
    # Calculate correlation with target
    correlations = []
    for col in feature_cols:
        # Exclude missing value codes
        valid_data = df[df[col] > -5]  # Exclude -9, -7, -8, -11
        if len(valid_data) > 100:  # Only if enough valid data
            corr = valid_data[[col, 'mietekalt']].corr().iloc[0, 1]
            correlations.append({
                'Feature': col,
                'Correlation': corr,
                'Abs_Correlation': abs(corr)
            })
    
    corr_df = pd.DataFrame(correlations).sort_values('Abs_Correlation', ascending=False)
    print(f"\nTop 15 features by absolute correlation with rent:")
    print(corr_df.head(15)[['Feature', 'Correlation']].to_string(index=False))
    
    # Plot top correlations
    top_corr = corr_df.head(15)
    plt.figure(figsize=(10, 8))
    colors = ['red' if x < 0 else 'green' for x in top_corr['Correlation']]
    plt.barh(top_corr['Feature'], top_corr['Correlation'], color=colors, alpha=0.7)
    plt.xlabel('Correlation with Cold Rent')
    plt.title('Top 15 Features by Correlation with Rent')
    plt.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
    plt.tight_layout()
    plt.savefig('feature_correlations.png', dpi=300, bbox_inches='tight')
    print("\nSaved: feature_correlations.png")
    plt.close()

def analyze_categorical_features(df):
    """Analyze categorical features."""
    print("\n" + "="*60)
    print("CATEGORICAL FEATURES ANALYSIS")
    print("="*60)
    
    # Identify categorical columns
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    
    if len(categorical_cols) == 0:
        # Check for numeric columns that might be categorical
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            unique_vals = df[col].nunique()
            if unique_vals < 20 and col not in ['obid', 'plz', 'blid', 'gid2019', 'kid2019']:
                categorical_cols.append(col)
    
    print(f"\nFound {len(categorical_cols)} categorical features:")
    for col in categorical_cols[:10]:  # Show first 10
        n_unique = df[col].nunique()
        print(f"  - {col}: {n_unique} unique values")

def generate_summary_report(df):
    """Generate overall summary report."""
    print("\n" + "="*60)
    print("DATASET SUMMARY REPORT")
    print("="*60)
    
    print(f"\nDataset Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"\nMemory Usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    
    print(f"\nData Types:")
    print(df.dtypes.value_counts())
    
    print(f"\nTarget Variable (mietekalt) Summary:")
    print(f"  Mean: €{df['mietekalt'].mean():.2f}")
    print(f"  Median: €{df['mietekalt'].median():.2f}")
    print(f"  Std Dev: €{df['mietekalt'].std():.2f}")
    print(f"  Range: €{df['mietekalt'].min():.2f} - €{df['mietekalt'].max():.2f}")

def main():
    """Main execution function."""
    print("Starting Exploratory Data Analysis...")
    print("="*60)
    
    # Load data
    df = load_data()
    
    # Run analyses
    generate_summary_report(df)
    analyze_target_variable(df)
    analyze_missing_values(df)
    analyze_numeric_features(df)
    analyze_categorical_features(df)
    
    print("\n" + "="*60)
    print("Exploratory Data Analysis Complete!")
    print("="*60)
    print("\nGenerated files:")
    print("  - rent_distribution.png")
    print("  - missing_values.png")
    print("  - feature_correlations.png")

if __name__ == "__main__":
    main()
