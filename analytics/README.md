# 📊 Module 2 — Analytics & Machine Learning Pipeline (`/analytics`)

## Subsystem Overview
Module 2 implements a complete Exploratory Data Analysis and Predictive Machine Learning Pipeline using the Titanic dataset loaded via `sns.load_dataset('titanic')` with an offline `analytics/data/titanic.csv` fallback. The module covers dataset profiling, percentage threshold missing value strategy ($<5\%$ drop rows, $5-30\%$ impute median, $>30\%$ drop column), univariate IQR outlier counts & mean/median/mode skewness ordering, bivariate survival breakdowns, 6x6 correlation matrix (`survived`, `pclass`, `age`, `sibsp`, `parch`, `fare`) excluding `adult_male`/`alone`, 4 multivariate charts, z-score check, stratified split, `ColumnTransformer` preprocessing (fit strictly on train split), 3 candidate classifiers (Logistic Regression, Decision Tree with `plot_tree`, Random Forest), 3-way imbalance strategy comparison (baseline vs `class_weight='balanced'` vs SMOTE on training fold only), `GridSearchCV` Random Forest tuning (OOB score), Linear Regression fare prediction side-task (MAE, RMSE, $R^2$, Adj $R^2$, residual plot heteroscedasticity), model comparison table, and complete pipeline serialization via `joblib.dump(full_pipeline, ...)`.

## Methodology & Pipeline Architecture

1. **Data Acquisition & Profiling (`data_loader.py`)**:
   - Network call `sns.load_dataset('titanic')` executed ONCE and saved to committed offline fallback `analytics/data/titanic.csv`.
   - Profiles shape (891 rows, 15 columns), missing counts, and missing percentages.

2. **Missing Value Strategy (`eda.py`)**:
   - `embarked`, `embark_town` (0.22% missing < 5% threshold): Dropped 2 rows.
   - `age` (19.87% missing in 5%-30% threshold): Imputed with median age (28.0 years).
   - `deck` (77.22% missing > 30% threshold): Dropped column due to high missingness.

3. **Exploratory Data Analysis (`eda.py`)**:
   - **Univariate Analysis**: Computed Q1, Q3, IQR, outlier counts for `age` (11 outliers) and `fare` (114 outliers). Verified right-skewed distribution for fare (Mean 32.20 > Median 14.45 > Mode 8.05).
   - **Bivariate Analysis**: Evaluated survival rates by sex (Female 74.2%, Male 18.9%), pclass (Class 1: 62.9%, Class 2: 47.3%, Class 3: 24.2%), and sex + pclass. Computed 6x6 correlation matrix excluding `adult_male` and `alone`. Top 2 correlations: `(pclass, fare, -0.55)` and `(sibsp, parch, 0.41)`.
   - **Z-Score Check**: Transformed `age` and `fare` using $z = (x - \mu)/\sigma$, confirming $\mu = 0$ and $\sigma = 1$.
   - **Multivariate Visualizations**: Exported 4 chart PNGs to `analytics/reports/`.

4. **Predictive Modeling & Evaluation (`preprocessing.py`, `models.py`, `evaluate.py`)**:
   - **Stratified Train/Test Split**: 80/20 train/test split on target `survived`.
   - **Preprocessing Pipeline**: `ColumnTransformer` with `SimpleImputer`, `OneHotEncoder`, and `StandardScaler` fit strictly on `X_train` to prevent data leakage.
   - **Classifiers**: Logistic Regression (Accuracy 80.9%, F1 0.734), Decision Tree (Accuracy 76.4%, F1 0.644, visualized via `plot_tree`), Random Forest (Accuracy 79.2%, F1 0.709).
   - **Imbalance Comparison**: Evaluated baseline, `class_weight='balanced'`, and SMOTE oversampling applied ONLY to the training fold.
   - **GridSearchCV Tuning**: Tuned Random Forest (`n_estimators`: [50, 100, 150], `max_depth`: [5, 10, 15], `max_features`: ['sqrt', 'log2']), obtaining OOB score 0.8186.
   - **Regression Side-Task**: Linear regression predicting `fare` (MAE: 20.67, RMSE: 42.44, $R^2$: 0.325, Adj $R^2$: 0.305, heteroscedastic funnel residual plot).
   - **Pipeline Serialization**: Saved complete fitted pipeline to `analytics/models/best_pipeline.joblib` with reload & inference verification.

## Execution Command

```bash
python analytics/src/pipeline.py
```
