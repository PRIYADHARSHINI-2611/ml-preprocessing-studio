# Outliers, Skewness, and Power Transformations

## IQR Outlier Capping (Winsorization)
The Interquartile Range (IQR) is defined as `IQR = Q3 - Q1`. Values below `Q1 - 1.5 * IQR` or above `Q3 + 1.5 * IQR` are flagged as statistical outliers.
- Instead of silently deleting outlier rows (which shrinks the dataset and risks losing rare valid cases), **IQR capping** clips extreme values to the lower and upper fences learned strictly from the training split.
- Capping protects linear models, k-NN, SVMs, and neural networks from disproportionate gradient/distance distortion.

## Handling Skewed Distributions (|skewness| > 1)
Highly skewed numeric features concentrate most observations on one side with a long tail on the other.
- For strictly non-negative right-skewed features (`min >= 0`), `log1p(x)` compresses large values smoothly while preserving zero.
- For features that include negative values or strong left skew, **Yeo-Johnson PowerTransformer** works across all real numbers and stabilizes variance toward a Gaussian-like shape.
- Apply outlier handling or transformations consistently inside a scikit-learn Pipeline fit on the training set only.
