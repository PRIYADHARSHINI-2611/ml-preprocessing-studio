# Missing Value Handling Best Practices

## Low Missingness (< 5%)
When a column has fewer than 5% missing entries, dropping rows would waste valid observations, while dropping the column loses predictive signal.
- For **symmetric numeric** features, **mean imputation** preserves the sample average.
- For **skewed numeric** features (|skew| > 1) or features with outliers, **median imputation** is preferred because the median is robust to extreme values.
- For **categorical** features, **mode (most frequent) imputation** preserves valid class labels without inventing artificial categories.

## Moderate Missingness (5% to 40%)
When 5% to 40% of values are missing, the fact that a value is missing can itself carry predictive information (Missing Not At Random or Missing At Random).
- Pair **median or mode imputation** with a **binary missingness indicator column** (`<col>__is_missing`).
- Tree-based and linear models can use the indicator flag to learn whether missingness correlates with the target variable.

## Severe Missingness (> 40% or 100%)
Columns with more than 40% missing values introduce heavy imputation bias and noise.
- Unless domain experts confirm the sparse column is essential, **dropping the column** avoids distorting model coefficients and feature importances.
- Columns with **100% missing values** carry zero information and must always be dropped.
