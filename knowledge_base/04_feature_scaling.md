# Feature Scaling Strategies

## StandardScaler (Z-score Standardization)
Centers features to mean 0 and unit variance (`(x - mean) / std`).
- Best default for approximately Gaussian numeric features used in logistic regression, SVMs, PCA, and neural networks.

## RobustScaler
Centers features using the median and scales by the Interquartile Range (`(x - median) / IQR`).
- Ideal when a column still contains outliers or skewed tails, because median and IQR are unaffected by extreme values.

## MinMaxScaler
Rescales values into a fixed `[0, 1]` range (`(x - min) / (max - min)`).
- Useful for bounded non-negative features, neural inputs, and distance-based algorithms when outliers have already been capped.
