# 🏠 Project: Automated Rent Prediction & Model Integrity Pipeline

## 🚀 Overview
I developed a scalable, end-to-end Machine Learning pipeline to predict German apartment rental prices using a massive dataset of **1.9 Million records**. The project focuses on **workflow automation**, **rigorous validation**, and **causal integrity** to move beyond simple "black-box" modeling to a production-ready analytical tool.

## 🛠️ Performance & Results
*   **Winner**: **Gradient Boosting Regressor**
*   **Accuracy**: **87.1% (R²)** of variance captured.
*   **Error (RMSE)**: **€139.45** (Honest prediction after removing data leakage).
*   **Impact**: Proved that ensemble methods reduce error by over **35%** compared to traditional regularized linear models (Ridge/Lasso).

---

## 🤖 The "Automation Engine"
The core of this project is a multi-stage **Automation Pipeline** (`rent_prediction_pipeline.py`) that executes the following lifecycle autonomously:

### 1. Automated Data Engineering
*   **Smart Sampling**: Programmatically handles 1.9M rows by sampling 100K for efficient iteration while maintaining statistical significance.
*   **Condition Cleaning**: Automatically detects and converts domain-specific missing codes (e.g., `-9`, `-7`) into NaNs to prevent biased medians.
*   **Feature Filtering**: Dynamically drops features with >80% missing data and eliminates non-predictive ID columns.

### 2. The Model Factory
The pipeline simultaneously trains and optimizes **five distinct architectures**:
1.  **Ridge Regression** (L2 Regularization)
2.  **Lasso Regression** (L1 Feature Selection)
3.  **Elastic Net** (Hybrid Regularization)
4.  **Random Forest** (Bootstrap Aggregation)
5.  **Gradient Boosting** (Sequential Error Correction)

### 3. Hyperparameter Optimization & CV
*   **Automated Tuning**: Used `GridSearchCV` with **5-fold Cross-Validation** to test hundreds of parameter combinations (alpha, learning rate, tree depth).
*   **Scalability**: Implemented `n_jobs=-1` for parallel processing, reducing tuning time by 4x.

---

## 🛡️ Critical Insight 1: Detecting Data Leakage
One of the most significant technical achievements was identifying a **Data Leakage** vulnerability. 
*   **The Discovery**: Initial models showed a "perfect" RMSE of €7.00. 
*   **The Audit**: I traced this back to the `rent_sqm` feature. Since `rent_sqm = rent / area`, the model was essentially solving a math equation rather than learning market patterns.
*   **The Solution**: I automated the exclusion of this variable to ensure the model's **causal integrity** and real-world applicability. This shifted the focus to *honest* variables like `wohnflaeche` (area) and `baujahr` (year built).

## 📍 Critical Insight 2: Geo-location for Accuracy (MSE Improvements)
*   **The Challenge**: Rent prices are heavily influenced by the location of the apartment. Ignoring location significantly hurts the overall predictive accuracy and Mean Squared Error (MSE).
*   **The Solution**: Integrated key geographic identifiers (like `plz` - zip code, `blid` - state, and `kid2019` - county) directly into the model. By implementing frequency encoding for high-cardinality location variables, the model accurately captures the premium associated with certain regions and significantly reduces the prediction MSE.

---

## 📈 Visual Analytics
The pipeline auto-generates a suite of performance reports:
*   **`feature_importance.png`**: Ranking the top 20 drivers of rent (Size, Rooms, Year).
*   **`model_comparison.png`**: A performance leaderboard comparing all 5 algorithms against a €100 target.
*   **`hyperparameter_optimization.png`**: Visualizing the "sweet spot" between bias and variance.

## 💻 Tech Stack
*   **Logic**: Python, NumPy, Scikit-Learn
*   **Data**: Pandas (Vectorized cleaning)
*   **Design**: Matplotlib, Seaborn (Custom themed visualizations)
*   **Methodology**: TDD (Test-Driven Development), Cross-Validation, Regularization Theory
