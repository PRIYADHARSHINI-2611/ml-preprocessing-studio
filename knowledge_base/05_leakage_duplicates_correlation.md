# Data Leakage Prevention, Duplicates, and Multicollinearity

## Preventing Data Leakage with Train/Test Splitting
Data leakage happens when statistics from validation or test rows influence preprocessing parameters such as means, medians, quantiles, scalers, or encoders.
- Always split the dataset into **training** and **test** sets **before** fitting any `Pipeline` or `ColumnTransformer`.
- Fit all imputers, IQR fences, encoders, and scalers exclusively on `X_train` (and `y_train` for target encoding), then call `.transform()` on `X_test`.

## Duplicate Rows and Constant / ID Columns
- **Duplicate rows** inflate training weights and leak identical examples across train/test boundaries; deduplicate early.
- **ID-like columns** (unique identifier per row such as `customer_id` or `uuid`) memorize row identity rather than generalizable patterns.
- **Constant columns** (only 1 unique value) have zero variance and provide zero predictive signal.

## High Correlation (> 0.90)
When two numeric predictors have Pearson correlation `|r| > 0.90`, they convey nearly identical information, causing unstable linear coefficients and redundant splits. Dropping one member of each highly correlated pair simplifies the model and improves interpretability.
