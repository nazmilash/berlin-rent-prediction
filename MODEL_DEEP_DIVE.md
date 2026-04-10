# 🎓 Complete Model Deep Dive: Regularization & Hyperparameter Optimization

> **⚠️ MAJOR UPDATE: Data Leakage Discovery**
> During our evaluation, we discovered that the feature `rent_sqm` was actually the result of `cold_rent / area`. 
> Since we were predicting `cold_rent`, including this feature was essentially giving the model the answer! 
> This is a classic case of **Data Leakage**. 
>
> We have successfully **removed `rent_sqm`** from the features list to ensure our results are based on real predictive patterns (location, size, rooms, etc.) rather than a simple mathematical calculation. 
>
> | Model | With Leakage (RMSE) | Without Leakage (RMSE) |
> |-------|---------------------|-----------------------|
> | Ridge | €95.45 | €218.85 |
> | Lasso | €95.47 | €218.85 |
> | Random Forest | €31.49 | €153.01 |
> | Gradient Boosting | €7.58 | **€139.45** |
>
> *Values below reflect the corrected, honest model performance.*

---

## Part 0: The Danger of Data Leakage

In real-world data science, **Data Leakage** is the biggest silent killer of models. It occurs when information from the target variable "leaks" into the training features.

**Our Leakage Example:**
- **Target Variable**: `mietekalt` (Cold Rent)
- **Problem Feature**: `rent_sqm` (Rent per square meter)
- **The Formula**: `rent_sqm = mietekalt / wohnflaeche`

**Why this broke the models:**
1. **Tree Models (RF/GB)**: These models are excellent at finding interactions. They quickly "figured out" that if you multiply `rent_sqm` by `wohnflaeche`, you get the exact answer. That's why Gradient Boosting originally reached an impossible **RMSE of €7.58**.
2. **Linear Models (Ridge/Lasso)**: Because these models only add features together ($w_1X_1 + w_2X_2$), they couldn't perfectly reproduce the multiplication. They still benefited (dropping to €95), but they couldn't "cheat" as effectively as the trees.

**The Lesson:** Always look for features that are mathematically derived from your target!

---

## Part 1: Understanding Regularization

### 🔴 The Problem: Overfitting

**Without Regularization:**
```python
# Simple Linear Regression
Rent = β₀ + β₁(size) + β₂(rooms) + β₃(balcony) + ... + β₃₄(feature_34)
```

**Problem**: With 34 features and 70,000 training samples, the model might learn:
- `β₁ = 50.234567` (size coefficient)
- `β₂ = 123.876543` (rooms coefficient)
- `β₃₄ = -0.00000123` (some irrelevant feature)

These **large, complex coefficients** fit training data perfectly but fail on new data (overfitting).

---

## Part 2: L2 Regularization (Ridge)

### 📐 The Math

**Ridge adds a penalty** for large coefficients:

```
Cost Function = MSE + α × (β₁² + β₂² + ... + β₃₄²)
                └─ Prediction Error    └─ L2 Penalty (squared weights)
```

**What α (alpha) does:**
- α = 0: No penalty → Regular linear regression
- α = 0.01: Small penalty → Slight shrinkage
- α = 1000: Large penalty → Coefficients forced near zero

### 🎯 Intuition: "Spread the Love"

**Example without Ridge:**
- Size coefficient: 100
- Rooms coefficient: 5
- Model relies heavily on size, ignores rooms

**With Ridge (α=0.5):**
- Size coefficient: 60 ↓
- Rooms coefficient: 25 ↑
- Model uses both features more evenly

**Ridge shrinks ALL coefficients** but keeps them all in the model.

### 🔍 Our Ridge Implementation (Lines 106-133)

```python
param_grid = {'alpha': np.logspace(-2, 6, 15)}
# Creates: [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000, ...]

ridge = GridSearchCV(
    Ridge(random_state=RANDOM_SEED),
    param_grid, 
    cv=5,  # 5-fold cross-validation
    scoring='neg_root_mean_squared_error'  # WHY NEGATIVE? See explanation below!
)

# 🤔 WHY "neg_root_mean_squared_error"?
# GridSearchCV MAXIMIZES scores (finds highest value)
# But RMSE should be MINIMIZED (lower is better)
# Solution: Use NEGATIVE RMSE so higher = better
#
# Example:
#   RMSE = 95     (we want this low)
#   neg_RMSE = -95 (GridSearchCV wants this "high", i.e. close to 0)
#
# After training:
#   best_score = -95  (highest neg_RMSE found)
#   actual_rmse = -(-95) = 95  (convert back to positive)
```

**GridSearchCV Process:**

1. **Split training data into 5 folds:**
   ```
   Fold 1: [Train: 80% | Validate: 20%]
   Fold 2: [Train: 80% | Validate: 20%]
   Fold 3: [Train: 80% | Validate: 20%]
   Fold 4: [Train: 80% | Validate: 20%]
   Fold 5: [Train: 80% | Validate: 20%]
   ```

2. **For EACH alpha value (15 total):**
   - Train Ridge model with α=0.01 on Fold 1-4, test on Fold 5
   - Train Ridge model with α=0.01 on Folds 1-3,5, test on Fold 4
   - ... (repeat for all 5 folds)
   - Calculate average RMSE across 5 folds
   
3. **Repeat for all 15 alphas** → Total: 15 × 5 = **75 model trainings**

4. **Select alpha with lowest average RMSE:**
   - ✅ **Winner: α = 7.1969** → Test RMSE = €218.85

**Why α=0.5179 won:**
- Too low (α=0.01): Not enough regularization → overfitting
- Too high (α=1000): Too much penalty → underfitting (coefficients near zero)
- α=0.5179: Sweet spot → good generalization

---

## Part 3: L1 Regularization (Lasso)

### 📐 The Math

**Lasso uses ABSOLUTE values** instead of squares:

```
Cost Function = MSE + α × (|β₁| + |β₂| + ... + |β₃₄|)
                └─ Prediction Error    └─ L1 Penalty (absolute weights)
```

### 🎯 Intuition: "Kill the Weak"

**Key Difference from Ridge:**
- **Ridge shrinks** coefficients toward zero
- **Lasso KILLS** coefficients (sets them exactly to 0)

**Example:**
```python
# Original 34 features
Features: [size, rooms, balcony, year, ..., irrelevant_feature_34]
Coefficients: [50, 30, 5, 2, ..., 0.001]

# After Lasso with α=0.12
Features selected: [size, rooms, balcony, year, ...]  ← Only 15 features!
Coefficients: [48, 28, 4, 1.5, ..., 0]  ← Rest are EXACTLY 0
```

**Lasso performs AUTOMATIC FEATURE SELECTION!**

### 🔍 Our Lasso Implementation (Lines 135-161)

```python
param_grid = {'alpha': np.logspace(-2, 3, 15)}
# Creates: [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000]
```

**Smaller range than Ridge** because Lasso is more aggressive.

**Results:**
- ✅ **Best α = 0.0518** → Test RMSE = €218.85
- **Features selected:** Lasso eliminated several redundant features, though its overall performance matched Ridge due to the linear nature of the data's remaining patterns.

**Why Lasso performed similarly to Ridge (€95.47 vs €95.45):**
- Both regularization methods prevent overfitting equally well
- The eliminated features were likely not very important anyway

---

## Part 4: Elastic Net (L1 + L2 Combined)

### 📐 The Math

**Elastic Net is a HYBRID:**

```
Cost Function = MSE + α × [l1_ratio × (|β₁| + ...) + (1-l1_ratio) × (β₁² + ...)]
                        └─ L1 component           └─ L2 component
```

**Two hyperparameters:**
- **α**: Overall regularization strength
- **l1_ratio**: Balance between L1 and L2
  - l1_ratio = 0: Pure Ridge (L2 only)
  - l1_ratio = 1: Pure Lasso (L1 only)
  - l1_ratio = 0.5: 50% L1, 50% L2

### 🎯 Intuition: "Best of Both Worlds"

**Why combine L1 and L2?**
- **L1 (Lasso)**: Feature selection, but unstable with correlated features
- **L2 (Ridge)**: Stable with correlated features, but keeps all features
- **Elastic Net**: Stable feature selection

**Example with correlated features:**
```
Features: size_sqm (99 m²) and size_sqft (1,065 sqft) ← Same thing!

Lasso: Randomly picks one, kills the other (unstable)
Ridge: Keeps both with small coefficients (stable but redundant)
Elastic Net: Keeps both but shrinks intelligently (stable + efficient)
```

### 🔍 Our Elastic Net Implementation (Lines 163-192)

```python
param_grid = {
    'alpha': np.logspace(-2, 3, 10),        # 10 alpha values
    'l1_ratio': [0.2, 0.5, 0.7, 0.9, 1.0]  # 5 l1_ratio values
}
# Total combinations: 10 × 5 = 50
# Total trainings: 50 × 5 folds = 250 models!
```

**GridSearchCV tries:**
- (α=0.01, l1_ratio=0.2), (α=0.01, l1_ratio=0.5), ...
- (α=0.03, l1_ratio=0.2), (α=0.03, l1_ratio=0.5), ...
- ... all 50 combinations

**Results:**
- ✅ **Best α = 0.0359, l1_ratio = 1.0** → Test RMSE = €218.85
- **l1_ratio=1.0 means it became PURE LASSO!**

**Why?** The data didn't have many correlated features, so pure Lasso was enough.

---

## Part 5: Random Forest (Ensemble - Bagging)

### 🌳 The Concept: "Wisdom of the Crowd"

**Single Decision Tree:**
```
         Is size > 75m²?
        /              \
     Yes                No
     /                    \
Is rooms > 2?        Is balcony = Yes?
   /    \               /        \
€800   €500          €600       €400
```

**Problem with single tree:**
- Overfits training data
- High variance (changes a lot with different data)

**Random Forest Solution:**
Build **500 different trees** (ensemble):

```
Tree 1: Trained on random sample 1 with random features
Tree 2: Trained on random sample 2 with random features
...
Tree 500: Trained on random sample 500 with random features

Final prediction = Average of all 500 trees
```

### 🎲 Bootstrap Aggregating (Bagging)

**For each tree:**
1. **Bootstrap**: Randomly sample 70,000 rows WITH replacement
   ```
   Original dataset: [Row 1, Row 2, Row 3, ..., Row 70,000]
   
   Tree 1 bootstrap sample (randomly pick 70K WITH replacement):
   Sample 1: [Row 1, Row 1, Row 3, Row 5, ..., Row 42,189] ← Row 1 appears twice!
   Note: Some rows missing, some duplicated
   → Build Tree 1 using ONLY this sample
   
   Tree 2 bootstrap sample (NEW random 70K WITH replacement):
   Sample 2: [Row 2, Row 4, Row 4, Row 6, ..., Row 15,723] ← Different from Tree 1!
   → Build Tree 2 using ONLY this sample
   
   ...repeat for all 500 trees, each gets its own unique bootstrap sample
   ```
   
   **Key insight:** YES, we randomly sample for EACH tree! That's why each tree
   sees different data and learns different patterns. Averaging 500 diverse trees
   reduces overfitting.

2. **Random feature subset**: At each split, only consider random subset of features
   - Total features: 34
   - Features per split: `max_features = 0.3` → 10 features

3. **Build tree** using this bootstrapped sample and random features

**Why this reduces overfitting:**
- Each tree sees different data → diverse predictions
- Each tree uses different features → uncorrelated errors
- Average of 500 trees → errors cancel out

### 🔍 Our Random Forest Implementation (Lines 194-225)

```python
param_grid = {
    'n_estimators': [200, 500],           # Number of trees in forest
    
    'max_features': ['sqrt', 0.3],        # Features to consider at each split
    # 'sqrt': Use sqrt(34) = 6 features per split (common default)
    # 0.3: Use 30% × 34 = 10 features per split
    # WHY limit? Forces trees to be diverse (not all use the same best features)
    
    'min_samples_split': [2, 5],          # Min samples needed to split a node
    # 2: Very flexible, can split nodes with just 2 samples → deep trees
    # 5: More conservative, requires 5+ samples → shallower trees
    
    'min_samples_leaf': [1, 2],           # Min samples required in EACH leaf node
    # 1: Allows leaves with single sample → very detailed predictions
    # 2: Each leaf must have 2+ samples → more generalized predictions
    # NOTE: This is NOT "1 or 2 leaves total"! It's the minimum SIZE of each leaf.
    
    'max_depth': [20, 30]                 # Maximum tree depth
}
# Total: 2×2×2×2×2 = 32 combinations
# Total trainings: 32 × 3 folds = 96 models
```

**Best Hyperparameters:**
```python
{
    'n_estimators': 500,        # 500 trees (more trees = better, but slower)
    'max_features': 0.3,        # 10 features per split (prevents overfitting)
    'min_samples_split': 2,     # Can split with just 2 samples (flexible)
    'min_samples_leaf': 1,      # Can have 1 sample in leaf (detailed predictions)
    'max_depth': 30             # Deep trees (capture complex patterns)
}
```

**Detailed Explanation of min_samples_split=2:**

```python
# At any node in the tree:
Node: [10 samples with avg rent = €650]

if num_samples >= min_samples_split:  # 10 >= 2? YES!
    # Try to split on best feature
    if size > 60m²:
        Left child:  [3 samples, avg = €800]  ← New node
        Right child: [7 samples, avg = €550]  ← New node
    # Split successful!
else:
    # Can't split, this becomes a LEAF node
    prediction = €650
```

**With min_samples_split=2:**
- Even nodes with just 2-3 samples can split → Very detailed trees
- Captures fine-grained patterns ("Studio apartments in Berlin-Mitte cost €750")
- Risk: Overfitting (too specific)
- Mitigated by: max_depth=30 and averaging 500 trees

**Example leaf with min_samples_leaf=1:**
```
Leaf node: [1 apartment]
Features: 85m², 3 rooms, balcony, Berlin, year 2015
Prediction: €1,250 (exact price from this single training example)

↑ This is ALLOWED with min_samples_leaf=1
↑ Would be REJECTED with min_samples_leaf=2 (needs 2+ samples per leaf)
```

**Result: RMSE = €153.01** (Much better than Ridge/Lasso!)

**Why Random Forest was much better:**
- Ridge/Lasso assume LINEAR relationships: `Rent = β₁×size + β₂×rooms + ...`
- Random Forest captures NON-LINEAR patterns:
  - "If size > 100m² AND rooms > 3 AND city = Berlin → €1200"
  - "If size < 50m² OR balcony = No → €400"

---

## Part 6: Gradient Boosting (Ensemble - Boosting)

### 🎯 The Concept: "Learn from Mistakes"

**Random Forest**: Build trees INDEPENDENTLY, average predictions
**Gradient Boosting**: Build trees SEQUENTIALLY, each correcting previous errors

### 📚 Step-by-Step Process

**Initial prediction:** Start with simple guess (average rent = €666)

**Iteration 1:**
```
Actual rents:     [€500, €800, €600, €900]
Predictions:      [€666, €666, €666, €666]
Errors (residuals): [-€166, +€134, -€66, +€234]

→ Train Tree 1 to predict these ERRORS
Tree 1 learns: "Predict -€166 for small apartments, +€234 for large ones"

New prediction = €666 + 0.05 × Tree1_prediction
                        └─ learning_rate = 0.05
```

**Iteration 2:**
```
Actual rents:     [€500, €800, €600, €900]
New predictions:  [€658, €678, €663, €677]  ← Better than €666!
New errors:       [-€158, +€122, -€63, +€223]

→ Train Tree 2 to predict these NEW errors
New prediction = €666 + 0.05×Tree1 + 0.05×Tree2
```

**Repeat 200 times:**
```
Final prediction = €666 + 0.05×Tree1 + 0.05×Tree2 + ... + 0.05×Tree200
```

**Each tree focuses on the HARDEST examples** (biggest errors from previous trees).

### 🔍 Our Gradient Boosting Implementation (Lines 227-256)

```python
param_grid = {
    'n_estimators': [100, 200],         # Number of sequential trees
    'learning_rate': [0.05, 0.1],       # How much each tree contributes
    'max_depth': [3, 5],                # Depth of each tree (shallow = better)
    'min_samples_split': [2, 5]         # Min samples to split
}
# Total: 2×2×2×2 = 16 combinations
```

**Best Hyperparameters:**
```python
{
    'n_estimators': 200,        # 200 sequential trees
    'learning_rate': 0.05,      # Small steps (slow learning = better generalization)
    'max_depth': 5,             # Shallow trees (each focuses on specific errors)
    'min_samples_split': 2      # Flexible splitting
}
```

**Result: RMSE = €139.45** (Winner)

**Why Gradient Boosting WON:**
1. **Sequential learning**: Each tree corrects previous mistakes
2. **Learning rate (0.1)**: Balanced steps for this specific dataset complexity
3. **Tree depth (5)**: Deeper trees (compared to depth=3) captured better interactions
4. **Focused on hard examples**: Apartments with unique locations or features

---

## Part 7: Hyperparameter Selection Summary

### 🔍 GridSearchCV: Exhaustive Search

**Process for ALL models:**
```python
for each hyperparameter combination:
    for each fold in cross-validation:
        train model on training folds
        evaluate on validation fold
        record RMSE
    calculate average RMSE across folds
select combination with LOWEST average RMSE
```

**Example: Ridge with 15 alphas × 5 folds:**
```
α=0.01: Fold1=€96.2, Fold2=€95.8, Fold3=€96.5, Fold4=€95.9, Fold5=€96.1 → Avg=€96.1
α=0.03: Fold1=€95.9, Fold2=€95.4, Fold3=€96.1, Fold4=€95.6, Fold5=€95.8 → Avg=€95.76
...
α=0.5179: Fold1=€94.8, Fold2=€95.1, Fold3=€95.0, Fold4=€94.9, Fold5=€95.2 → Avg=€95.0 ✓ BEST
...
α=1000: Fold1=€120.5, Fold2=€121.1, ... → Avg=€120.8 (too much regularization)
```

### 📊 Final Results Explained

| Model | RMSE | R² | Status |
|-------|------|----|--------|
| **Gradient Boosting** | **€139.45** | 0.8708 | 🏆 Best |
| **Random Forest** | **€153.01** | 0.8445 | Good |
| **Ridge** | **€218.85** | 0.6818 | Baseline |
| **Lasso** | **€218.85** | 0.6818 | Baseline |
| **Elastic Net** | **€218.85** | 0.6818 | Baseline |

**Target Gap: €39.45**
Without the leakage feature, we are roughly €39 away from our ambitious €100 target. This is typical for real-world messy data without "cheat codes".

---

## 🎤 Explain It Like You're Teaching

**"Our modeling process revealed a critical insight about data quality:**

1. **The Leakage Discovery**: We found that `rent_sqm` was actually hiding the target variable (`rent`) inside it. By removing it, our world-class RMSE of €7.58 jumped to a more realistic €139.45. This was a vital 'honest check' that protected the integrity of our results.

2. **Ridge/Lasso/Elastic Net (€218)**: These models provided our baseline. However, because they assume rent is a simple linear sum of features, they missed the complex interactions between size, location, and property type.

3. **Random Forest (€153)** and **Gradient Boosting (€139)**: These models captured those non-linear patterns much more effectively. Gradient Boosting won because it sequentially corrected its own mistakes, eventually capturing 87% of the variance in rent prices."

---

## 🧪 Quick Validation

Want to verify hyperparameter search worked? Run:

```python
# See all tried combinations and their scores
print(ridge.cv_results_)  # Shows all 15 alphas and their CV scores
```

This will show you WHY α=0.5179 was chosen over others!
