# Categorical Feature Encoding Guidelines

## Ordinal Encoding
When categories follow a meaningful natural order (such as `Low < Medium < High`, `Poor < Fair < Good < Excellent`, or `Starter < Pro < Enterprise`), **Ordinal Encoding** maps each level to an ordered integer (`0, 1, 2, ...`). This preserves rank relationships without expanding feature dimensionality.

## Low-Cardinality One-Hot Encoding (<= 10 unique values)
Nominal categories with no inherent ranking (such as `Region` or `Payment Method`) should use **One-Hot Encoding** with `handle_unknown="ignore"`.
- One-hot encoding prevents models from assuming false numerical ordering between unrelated categories.
- Setting `handle_unknown="ignore"` ensures unseen categories in test or production data do not crash inference.

## High-Cardinality Encoding (> 10 unique values)
Applying one-hot encoding to columns with dozens or hundreds of categories creates sparse, high-dimensional feature matrices that cause overfitting and memory bloat.
- **Frequency Encoding** replaces each category with its normalized occurrence rate learned from the training split, keeping dimensionality at 1 column.
- **Target Encoding** replaces each category with the smoothed mean of the target variable computed strictly on the training split to avoid target leakage.
