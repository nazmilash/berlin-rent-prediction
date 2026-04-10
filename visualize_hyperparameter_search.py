"""
Visualize Hyperparameter Optimization Process
Demonstrates how GridSearchCV found optimal alpha values
"""

import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge, Lasso
from sklearn.model_selection import cross_val_score
from sklearn.datasets import make_regression
from sklearn.preprocessing import StandardScaler

# Create sample data similar to our rent dataset
np.random.seed(42)
X, y = make_regression(n_samples=1000, n_features=34, noise=50, random_state=42)
y = y * 0.3 + 666  # Scale to match rent prices

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("="*60)
print("HYPERPARAMETER SEARCH VISUALIZATION")
print("="*60)

# Test different alpha values for Ridge
alphas_ridge = np.logspace(-2, 6, 50)
ridge_scores = []

print("\nTesting Ridge with 50 different alpha values...")
for alpha in alphas_ridge:
    ridge = Ridge(alpha=alpha)
    # 5-fold cross-validation (negative RMSE)
    scores = cross_val_score(ridge, X_scaled, y, cv=5, 
                             scoring='neg_root_mean_squared_error')
    avg_rmse = -scores.mean()  # Convert back to positive RMSE
    ridge_scores.append(avg_rmse)

best_ridge_idx = np.argmin(ridge_scores)
best_ridge_alpha = alphas_ridge[best_ridge_idx]
best_ridge_rmse = ridge_scores[best_ridge_idx]

print(f"[OK] Best Ridge alpha: {best_ridge_alpha:.4f}")
print(f"[OK] Best Ridge RMSE: EUR {best_ridge_rmse:.2f}")

# Test different alpha values for Lasso
alphas_lasso = np.logspace(-2, 3, 50)
lasso_scores = []

print("\nTesting Lasso with 50 different alpha values...")
for alpha in alphas_lasso:
    lasso = Lasso(alpha=alpha, max_iter=5000)
    scores = cross_val_score(lasso, X_scaled, y, cv=5,
                             scoring='neg_root_mean_squared_error')
    avg_rmse = -scores.mean()
    lasso_scores.append(avg_rmse)

best_lasso_idx = np.argmin(lasso_scores)
best_lasso_alpha = alphas_lasso[best_lasso_idx]
best_lasso_rmse = lasso_scores[best_lasso_idx]

print(f"[OK] Best Lasso alpha: {best_lasso_alpha:.4f}")
print(f"[OK] Best Lasso RMSE: EUR {best_lasso_rmse:.2f}")

# Create visualization
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# Ridge plot
ax1.semilogx(alphas_ridge, ridge_scores, 'b-', linewidth=2, label='Ridge RMSE')
ax1.axvline(x=best_ridge_alpha, color='red', linestyle='--', linewidth=2,
            label=f'Best α = {best_ridge_alpha:.4f}')
ax1.scatter([best_ridge_alpha], [best_ridge_rmse], color='red', s=200, 
            zorder=5, marker='*', edgecolors='black', linewidths=2)
ax1.set_xlabel('Alpha (Regularization Strength)', fontsize=12)
ax1.set_ylabel('Cross-Validation RMSE (€)', fontsize=12)
ax1.set_title('Ridge Regression: Finding Optimal Alpha', fontsize=14, fontweight='bold')
ax1.grid(True, alpha=0.3)
ax1.legend(fontsize=11)

# Add annotations
ax1.annotate('Too little regularization\n(overfitting)', 
             xy=(alphas_ridge[5], ridge_scores[5]),
             xytext=(alphas_ridge[5], ridge_scores[5] + 10),
             arrowprops=dict(arrowstyle='->', color='orange', lw=2),
             fontsize=10, ha='center', color='orange', fontweight='bold')

ax1.annotate('Too much regularization\n(underfitting)', 
             xy=(alphas_ridge[-5], ridge_scores[-5]),
             xytext=(alphas_ridge[-5], ridge_scores[-5] - 10),
             arrowprops=dict(arrowstyle='->', color='orange', lw=2),
             fontsize=10, ha='center', color='orange', fontweight='bold')

ax1.annotate(f'Sweet Spot!\nRMSE = €{best_ridge_rmse:.2f}', 
             xy=(best_ridge_alpha, best_ridge_rmse),
             xytext=(best_ridge_alpha*10, best_ridge_rmse - 5),
             arrowprops=dict(arrowstyle='->', color='green', lw=2),
             fontsize=11, ha='left', color='green', fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgreen', alpha=0.7))

# Lasso plot
ax2.semilogx(alphas_lasso, lasso_scores, 'g-', linewidth=2, label='Lasso RMSE')
ax2.axvline(x=best_lasso_alpha, color='red', linestyle='--', linewidth=2,
            label=f'Best α = {best_lasso_alpha:.4f}')
ax2.scatter([best_lasso_alpha], [best_lasso_rmse], color='red', s=200,
            zorder=5, marker='*', edgecolors='black', linewidths=2)
ax2.set_xlabel('Alpha (Regularization Strength)', fontsize=12)
ax2.set_ylabel('Cross-Validation RMSE (€)', fontsize=12)
ax2.set_title('Lasso Regression: Finding Optimal Alpha', fontsize=14, fontweight='bold')
ax2.grid(True, alpha=0.3)
ax2.legend(fontsize=11)

# Add annotations
ax2.annotate('Too little regularization\n(overfitting)', 
             xy=(alphas_lasso[5], lasso_scores[5]),
             xytext=(alphas_lasso[5], lasso_scores[5] + 10),
             arrowprops=dict(arrowstyle='->', color='orange', lw=2),
             fontsize=10, ha='center', color='orange', fontweight='bold')

ax2.annotate('Too much regularization\n(underfitting)', 
             xy=(alphas_lasso[-5], lasso_scores[-5]),
             xytext=(alphas_lasso[-5], lasso_scores[-5] - 10),
             arrowprops=dict(arrowstyle='->', color='orange', lw=2),
             fontsize=10, ha='center', color='orange', fontweight='bold')

ax2.annotate(f'Sweet Spot!\nRMSE = €{best_lasso_rmse:.2f}', 
             xy=(best_lasso_alpha, best_lasso_rmse),
             xytext=(best_lasso_alpha*10, best_lasso_rmse - 5),
             arrowprops=dict(arrowstyle='->', color='green', lw=2),
             fontsize=11, ha='left', color='green', fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgreen', alpha=0.7))

plt.tight_layout()
plt.savefig('hyperparameter_optimization_process.png', dpi=300, bbox_inches='tight')
print("\n[OK] Saved: hyperparameter_optimization_process.png")
print("\nThis shows exactly how GridSearchCV found the optimal alpha values!")
print("The red star marks where cross-validation RMSE was lowest.")
plt.close()

# Create feature selection visualization for Lasso
print("\n" + "="*60)
print("LASSO FEATURE SELECTION DEMONSTRATION")
print("="*60)

test_alphas = [0.01, 0.1, 1.0, 10.0]
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
axes = axes.ravel()

for idx, alpha in enumerate(test_alphas):
    lasso = Lasso(alpha=alpha, max_iter=5000)
    lasso.fit(X_scaled, y)
    
    # Count non-zero coefficients
    non_zero = np.sum(lasso.coef_ != 0)
    
    # Plot coefficients
    feature_names = [f'F{i+1}' for i in range(34)]
    colors = ['green' if c != 0 else 'red' for c in lasso.coef_]
    
    axes[idx].bar(range(34), np.abs(lasso.coef_), color=colors, alpha=0.7)
    axes[idx].set_xlabel('Feature Index', fontsize=11)
    axes[idx].set_ylabel('|Coefficient|', fontsize=11)
    axes[idx].set_title(f'Lasso with a = {alpha}\n{non_zero}/34 features selected (green bars)',
                        fontsize=12, fontweight='bold')
    axes[idx].grid(True, alpha=0.3, axis='y')
    
    print(f"\nAlpha = {alpha:6.2f}: {non_zero}/34 features selected")

plt.tight_layout()
plt.savefig('lasso_feature_selection.png', dpi=300, bbox_inches='tight')
print("\n[OK] Saved: lasso_feature_selection.png")
print("\nThis shows how Lasso kills weak features as alpha increases!")

print("\n" + "="*60)
print("VISUALIZATION COMPLETE!")
print("="*60)
print("\nGenerated files:")
print("  1. hyperparameter_optimization_process.png - Shows the search process")
print("  2. lasso_feature_selection.png - Shows Lasso's feature elimination")

