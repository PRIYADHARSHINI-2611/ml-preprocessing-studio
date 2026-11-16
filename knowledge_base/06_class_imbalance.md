# Class Imbalance in Classification Tasks

## Why Class Imbalance Matters
When the minority class represents a small fraction of training labels (for example, < 25% or imbalance ratio >= 3:1), standard classifiers can achieve high accuracy simply by predicting the majority class while failing on the rare class of interest (such as fraud or churn).

## Recommended Mitigations
- **Class Weights (`class_weight="balanced"`)**: Reweights the loss function inversely proportional to class frequencies without altering or fabricating rows. This is the safest default.
- **SMOTE Oversampling (Training Split Only)**: Generates synthetic minority examples in feature space. Never apply SMOTE before splitting into train and test sets, or synthetic neighbors from test rows will leak into training and produce artificially inflated evaluation scores.
- Always evaluate imbalanced classifiers using F1-score, Precision-Recall AUC, or balanced accuracy rather than raw accuracy alone.
