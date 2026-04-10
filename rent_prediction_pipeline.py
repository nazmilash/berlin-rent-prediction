"""
Optimized Rent Price Prediction Pipeline
Optimization: Smaller hyperparameter grids, progress tracking, efficient models
"""

import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.tree import plot_tree
import warnings
warnings.filterwarnings('ignore')

# Configuration
DATA_PATH = "CampusFile_WM_cities_class.csv"
SAMPLE_SIZE = 100000
RANDOM_SEED = 42
TEST_SIZE = 0.3
TARGET_RMSE = 100

np.random.seed(RANDOM_SEED)

def print_progress(message):
    """Print with immediate flush for progress tracking."""
    print(message)
    sys.stdout.flush()

def load_and_prepare_data():
    """Load, clean, and prepare data in one step."""
    print_progress("\n" + "="*60)
    print_progress("LOADING & PREPARING DATA")
    print_progress("="*60)
    
    # Count and sample
    total_rows = sum(1 for _ in open(DATA_PATH)) - 1
    print_progress(f"Total rows: {total_rows:,}")
    
    skip_idx = np.random.RandomState(RANDOM_SEED).choice(
        range(1, total_rows + 1), 
        size=total_rows - SAMPLE_SIZE, 
        replace=False
    )
    
    print_progress(f"Loading {SAMPLE_SIZE:,} random samples...")
    df = pd.read_csv(DATA_PATH, skiprows=skip_idx)
    print_progress(f"[OK] Loaded {len(df):,} rows, {len(df.columns)} columns")
    
    # Convert missing codes to NaN
    missing_codes = [-9, -7, -8, -11]
    print_progress(f"Converting missing codes {missing_codes} to NaN...")
    df.replace(missing_codes, np.nan, inplace=True)
    
    # Drop columns with >80% missing
    missing_pct = df.isnull().sum() / len(df) * 100
    high_missing = missing_pct[missing_pct > 80].index.tolist()
    print_progress(f"Dropping {len(high_missing)} columns with >80% missing")
    df = df.drop(columns=high_missing)
    
    # Drop ID columns, but carefully keep geo-location columns (plz, blid, kid2019)
    id_cols = ['obid', 'gid2019', 'spell', 'dataset_version']
    id_cols = [col for col in id_cols if col in df.columns]
    df = df.drop(columns=id_cols)
    
    # Ensure geo location columns are treated properly (convert to string for categorical encoding if few unique, else frequency encoding)
    for geo_col in ['blid', 'kid2019', 'plz']:
        if geo_col in df.columns:
            # We want to use geo_col, but if it has too many unique values, one-hot encoding will explode.
            # Convert to string to treat as categorical. Frequency encoding for high cardinality.
            df[geo_col] = df[geo_col].astype(str)
            if df[geo_col].nunique() > 50:
                # Frequency encode high cardinality geo-locations
                freq = df[geo_col].value_counts(normalize=True)
                df[f'{geo_col}_freq'] = df[geo_col].map(freq)
                df = df.drop(columns=[geo_col])
    
    # Separate target
    y = df['mietekalt'].copy()
    X = df.drop(['mietekalt', 'rent_sqm'], axis=1, errors='ignore')
    # Dropping rent_sqm here
    
    print_progress(f"\nTarget (rent) stats: Mean=€{y.mean():.2f}, Median=€{y.median():.2f}, Std=€{y.std():.2f}")
    
    # Feature engineering
    print_progress(f"\nPreparing features...")
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(include=['object']).columns.tolist()
    
    # Impute numeric features
    for col in numeric_features:
        if X[col].isnull().any():
            X[col].fillna(X[col].median(), inplace=True)
    
    # Encode categorical features
    for col in categorical_features:
        X[col].fillna('Unknown', inplace=True)
        if X[col].nunique() < 50:
            dummies = pd.get_dummies(X[col], prefix=col, drop_first=True)
            X = pd.concat([X, dummies], axis=1)
        X = X.drop(col, axis=1)
    
    print_progress(f"[OK] Final features: {X.shape[1]}")
    
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED
    )
    
    print_progress(f"[OK] Train: {len(X_train):,}, Test: {len(X_test):,}\n")
    
    return X_train, X_test, y_train, y_test, X.columns.tolist()

def train_ridge(X_train, X_test, y_train, y_test):
    """Train Ridge Regression."""
    print_progress("\n" + "="*60)
    print_progress("MODEL 1/5: RIDGE REGRESSION")
    print_progress("="*60)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Smaller grid for speed
    param_grid = {'alpha': np.logspace(-2, 6, 15)}
    
    print_progress(f"GridSearchCV with {len(param_grid['alpha'])} alpha values...")
    ridge = GridSearchCV(
        Ridge(random_state=RANDOM_SEED),
        param_grid, cv=5, scoring='neg_root_mean_squared_error', n_jobs=-1
    )
    ridge.fit(X_train_scaled, y_train)
    
    y_pred = ridge.predict(X_test_scaled)
    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    test_r2 = r2_score(y_test, y_pred)
    
    print_progress(f"[DONE] Best alpha: {ridge.best_params_['alpha']:.4f}")
    print_progress(f"       Test RMSE: €{test_rmse:.2f}, R²: {test_r2:.4f}")
    
    return {'name': 'Ridge', 'rmse': test_rmse, 'r2': test_r2, 'model': ridge, 'scaler': scaler}

def train_lasso(X_train, X_test, y_train, y_test):
    """Train Lasso Regression."""
    print_progress("\n" + "="*60)
    print_progress("MODEL 2/5: LASSO REGRESSION")
    print_progress("="*60)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    param_grid = {'alpha': np.logspace(-2, 3, 15)}
    
    print_progress(f"GridSearchCV with {len(param_grid['alpha'])} alpha values...")
    lasso = GridSearchCV(
        Lasso(random_state=RANDOM_SEED, max_iter=5000),
        param_grid, cv=5, scoring='neg_root_mean_squared_error', n_jobs=-1
    )
    lasso.fit(X_train_scaled, y_train)
    
    y_pred = lasso.predict(X_test_scaled)
    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    test_r2 = r2_score(y_test, y_pred)
    
    print_progress(f"[DONE] Best alpha: {lasso.best_params_['alpha']:.4f}")
    print_progress(f"       Test RMSE: €{test_rmse:.2f}, R²: {test_r2:.4f}")
    
    return {'name': 'Lasso', 'rmse': test_rmse, 'r2': test_r2, 'model': lasso, 'scaler': scaler}

def train_elastic_net(X_train, X_test, y_train, y_test):
    """Train Elastic Net."""
    print_progress("\n" + "="*60)
    print_progress("MODEL 3/5: ELASTIC NET")
    print_progress("="*60)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    param_grid = {
        'alpha': np.logspace(-2, 3, 10),
        'l1_ratio': [0.2, 0.5, 0.7, 0.9, 1.0]
    }
    
    print_progress(f"GridSearchCV with {len(param_grid['alpha']) * len(param_grid['l1_ratio'])} combinations...")
    elastic = GridSearchCV(
        ElasticNet(random_state=RANDOM_SEED, max_iter=5000),
        param_grid, cv=5, scoring='neg_root_mean_squared_error', n_jobs=-1
    )
    elastic.fit(X_train_scaled, y_train)
    
    y_pred = elastic.predict(X_test_scaled)
    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    test_r2 = r2_score(y_test, y_pred)
    
    print_progress(f"[DONE] Best alpha: {elastic.best_params_['alpha']:.4f}, l1_ratio: {elastic.best_params_['l1_ratio']:.2f}")
    print_progress(f"       Test RMSE: €{test_rmse:.2f}, R²: {test_r2:.4f}")
    
    return {'name': 'Elastic Net', 'rmse': test_rmse, 'r2': test_r2, 'model': elastic, 'scaler': scaler}

def train_random_forest(X_train, X_test, y_train, y_test):
    """Train Random Forest with optimized grid."""
    print_progress("\n" + "="*60)
    print_progress("MODEL 4/5: RANDOM FOREST")
    print_progress("="*60)
    
    # Optimized smaller grid
    param_grid = {
        'n_estimators': [200, 500],
        'max_features': ['sqrt', 0.3],
        'min_samples_split': [2, 5],
        'min_samples_leaf': [1, 2],
        'max_depth': [20, 30]
    }
    
    total_combos = np.prod([len(v) for v in param_grid.values()])
    print_progress(f"GridSearchCV with {total_combos} combinations (3-fold CV for speed)...")
    
    rf = GridSearchCV(
        RandomForestRegressor(random_state=RANDOM_SEED, n_jobs=-1),
        param_grid, cv=3, scoring='neg_root_mean_squared_error', n_jobs=2, verbose=1
    )
    rf.fit(X_train, y_train)
    
    y_pred = rf.predict(X_test)
    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    test_r2 = r2_score(y_test, y_pred)
    
    print_progress(f"\n[DONE] Best params: {rf.best_params_}")
    print_progress(f"       Test RMSE: €{test_rmse:.2f}, R²: {test_r2:.4f}")
    
    return {'name': 'Random Forest', 'rmse': test_rmse, 'r2': test_r2, 'model': rf}

def train_gradient_boosting(X_train, X_test, y_train, y_test):
    """Train Gradient Boosting."""
    print_progress("\n" + "="*60)
    print_progress("MODEL 5/5: GRADIENT BOOSTING")
    print_progress("="*60)
    
    param_grid = {
        'n_estimators': [100, 200],
        'learning_rate': [0.05, 0.1],
        'max_depth': [3, 5],
        'min_samples_split': [2, 5]
    }
    
    total_combos = np.prod([len(v) for v in param_grid.values()])
    print_progress(f"GridSearchCV with {total_combos} combinations...")
    
    gb = GridSearchCV(
        GradientBoostingRegressor(random_state=RANDOM_SEED),
        param_grid, cv=3, scoring='neg_root_mean_squared_error', n_jobs=-1, verbose=1
    )
    gb.fit(X_train, y_train)
    
    y_pred = gb.predict(X_test)
    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    test_r2 = r2_score(y_test, y_pred)
    
    print_progress(f"\n[DONE] Best params: {gb.best_params_}")
    print_progress(f"       Test RMSE: €{test_rmse:.2f}, R²: {test_r2:.4f}")
    
    return {'name': 'Gradient Boosting', 'rmse': test_rmse, 'r2': test_r2, 'model': gb}

def visualize_best_model(best_result, X_train, feature_names):
    """Create visualizations for the best model."""
    print_progress("\n" + "="*60)
    print_progress("CREATING VISUALIZATIONS")
    print_progress("="*60)
    
    model_name = best_result['name']
    
    if 'Random Forest' in model_name or 'Gradient' in model_name:
        best_model = best_result['model'].best_estimator_
        
        # Feature importance
        importances = best_model.feature_importances_
        indices = np.argsort(importances)[::-1][:20]
        
        plt.figure(figsize=(12, 8))
        plt.title(f'Top 20 Feature Importances - {model_name}', fontsize=14)
        plt.barh(range(20), importances[indices], align='center', color='skyblue')
        plt.yticks(range(20), [feature_names[i] for i in indices])
        plt.xlabel('Importance Score')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
        print_progress("[OK] Saved: feature_importance.png")
        plt.close()
        
        # Tree visualization for Random Forest
        if 'Random Forest' in model_name:
            fig, ax = plt.subplots(figsize=(20, 10))
            plot_tree(
                best_model.estimators_[0],
                feature_names=feature_names,
                filled=True,
                ax=ax,
                max_depth=3,
                fontsize=8
            )
            ax.set_title(f'{model_name} - Sample Tree (Top 3 Levels)', fontsize=16)
            plt.tight_layout()
            plt.savefig('random_forest_tree.png', dpi=300, bbox_inches='tight')
            print_progress("[OK] Saved: random_forest_tree.png")
            plt.close()

def compare_and_select_best(results):
    """Compare all models and select the best."""
    print_progress("\n" + "="*60)
    print_progress("MODEL COMPARISON")
    print_progress("="*60)
    
    # Sort by RMSE
    results_sorted = sorted(results, key=lambda x: x['rmse'])
    
    print_progress("\nRanking by Test RMSE:")
    print_progress("-" * 60)
    for i, r in enumerate(results_sorted, 1):
        status = "[PASS]" if r['rmse'] <= TARGET_RMSE else "[FAIL]"
        print_progress(f"{i}. {r['name']:20s} RMSE: €{r['rmse']:6.2f}  R²:{r['r2']:6.4f}  {status}")
    
    best = results_sorted[0]
    
    print_progress("\n" + "="*60)
    print_progress(f"*** BEST MODEL: {best['name']} ***")
    print_progress("="*60)
    print_progress(f"Test RMSE: €{best['rmse']:.2f}")
    print_progress(f"Test R²: {best['r2']:.4f}")
    
    if best['rmse'] <= TARGET_RMSE:
        print_progress(f"\n[SUCCESS] RMSE ({best['rmse']:.2f}) <= Target ({TARGET_RMSE})")
    else:
        print_progress(f"\n[NEEDS IMPROVEMENT] RMSE ({best['rmse']:.2f}) > Target ({TARGET_RMSE})")
        print_progress(f"Gap to target: €{best['rmse'] - TARGET_RMSE:.2f}")
    
    # Visualization
    fig, ax = plt.subplots(figsize=(10, 6))
    names = [r['name'] for r in results_sorted]
    rmses = [r['rmse'] for r in results_sorted]
    colors = ['green' if r <= TARGET_RMSE else 'orange' for r in rmses]
    
    ax.barh(names, rmses, color=colors, alpha=0.7)
    ax.axvline(x=TARGET_RMSE, color='red', linestyle='--', linewidth=2, label=f'Target = €{TARGET_RMSE}')
    ax.set_xlabel('Test RMSE (€)', fontsize=12)
    ax.set_title('Model Performance Comparison', fontsize=14)
    ax.legend()
    plt.tight_layout()
    plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
    print_progress("\n[OK] Saved: model_comparison.png")
    plt.close()
    
    return best

def main():
    """Main execution."""
    print_progress("\n" + "="*60)
    print_progress("RENT PRICE PREDICTION PIPELINE")
    print_progress(f"Target: RMSE <= €{TARGET_RMSE}")
    print_progress("="*60)
    
    # Load and prepare
    X_train, X_test, y_train, y_test, feature_names = load_and_prepare_data()
    
    # Train all models
    results = []
    results.append(train_ridge(X_train, X_test, y_train, y_test))
    results.append(train_lasso(X_train, X_test, y_train, y_test))
    results.append(train_elastic_net(X_train, X_test, y_train, y_test))
    results.append(train_random_forest(X_train, X_test, y_train, y_test))
    results.append(train_gradient_boosting(X_train, X_test, y_train, y_test))
    
    # Compare and select best
    best = compare_and_select_best(results)
    
    # Visualize best model
    visualize_best_model(best, X_train, feature_names)
    
    print_progress("\n" + "="*60)
    print_progress("PIPELINE COMPLETE!")
    print_progress("="*60)
    print_progress("\nGenerated files:")
    print_progress("  - feature_importance.png")
    print_progress("  - model_comparison.png")
    if 'Random Forest' in best['name']:
        print_progress("  - random_forest_tree.png")

if __name__ == "__main__":
    main()
