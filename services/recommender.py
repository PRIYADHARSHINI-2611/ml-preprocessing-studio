"""Rule-based preprocessing recommendation engine.

Translates Phase 1 profiling diagnostics into explainable, column-level and
dataset-level preprocessing recommendations with plain-English justifications,
confidence ratings, and alternative choices for user approval.
"""

from __future__ import annotations

from typing import Any

TECHNIQUE_LABELS: dict[str, str] = {
    "drop_duplicates": "Remove Duplicate Rows",
    "drop_column": "Drop Column",
    "parse_numeric": "Parse Numeric Text to Float",
    "impute_mean": "Impute Missing with Mean",
    "impute_median": "Impute Missing with Median",
    "impute_mode": "Impute Missing with Mode (Most Frequent)",
    "impute_median_indicator": "Median Imputation + Missing Indicator",
    "impute_mode_indicator": "Mode Imputation + Missing Indicator",
    "log1p_transform": "Log1p Skewness Transform",
    "yeo_johnson": "PowerTransformer (Yeo-Johnson)",
    "iqr_cap": "IQR Outlier Capping (Winsorize)",
    "ordinal_encode": "Ordinal Encoding",
    "onehot_encode": "One-Hot Encoding",
    "frequency_encode": "Frequency Encoding",
    "target_encode": "Target Encoding (Train-Fold Smoothed)",
    "standard_scaler": "StandardScaler (Z-Score)",
    "minmax_scaler": "MinMaxScaler [0, 1]",
    "robust_scaler": "RobustScaler (Median/IQR)",
    "drop_correlated": "Drop Redundant Correlated Column",
    "class_weight_balanced": "Use Class Weights / Train-Only SMOTE Note",
    "none": "No Action (Keep As-Is)",
}


# Constructs a uniform recommendation dictionary with UI-selectable options and
# default accepted state so users can accept, reject, or change any step.
def make_recommendation(
    rec_id: str,
    scope: str,
    column: str | None,
    step_category: str,
    issue: str,
    technique: str,
    reason: str,
    confidence: str,
    allowed_options: list[str],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a structured preprocessing recommendation record."""
    options = [
        {"value": opt, "label": TECHNIQUE_LABELS.get(opt, opt)}
        for opt in allowed_options
    ]
    return {
        "id": rec_id,
        "scope": scope,
        "column": column,
        "step_category": step_category,
        "issue": issue,
        "recommended_technique": technique,
        "recommended_label": TECHNIQUE_LABELS.get(technique, technique),
        "selected_technique": technique,
        "status": "accepted",
        "reason": reason,
        "confidence": confidence,
        "allowed_options": options,
        "extra": extra or {},
    }


# Recommends dataset-wide actions (duplicate removal, correlated feature pruning,
# and class imbalance strategy) that span multiple columns or rows.
def build_dataset_level_recommendations(
    profile: dict[str, Any], dropped_columns: set[str]
) -> list[dict[str, Any]]:
    """Generate dataset-level recommendations for duplicates, correlation, and imbalance."""
    recs: list[dict[str, Any]] = []

    dup_count = profile.get("duplicate_count", 0)
    if dup_count > 0:
        recs.append(
            make_recommendation(
                rec_id="dataset__duplicates",
                scope="dataset",
                column=None,
                step_category="deduplication",
                issue=f"{dup_count} duplicate row(s) found",
                technique="drop_duplicates",
                reason=(
                    f"Detected {dup_count} exact duplicate rows. Removing duplicates prevents "
                    "models from overweighting repeated records and leaking identical rows across train/test splits."
                ),
                confidence="High",
                allowed_options=["drop_duplicates", "none"],
            )
        )

    col_lookup = {c["name"]: c for c in profile.get("columns", [])}
    seen_corr_drops: set[str] = set()
    for pair in profile.get("high_correlation_pairs", []):
        col_a = pair["column_a"]
        col_b = pair["column_b"]
        corr = pair["correlation"]
        if col_a in dropped_columns or col_b in dropped_columns:
            continue
        if col_a in seen_corr_drops or col_b in seen_corr_drops:
            continue

        # Prefer dropping whichever correlated column has more missing values.
        miss_a = col_lookup.get(col_a, {}).get("missing_pct", 0.0)
        miss_b = col_lookup.get(col_b, {}).get("missing_pct", 0.0)
        drop_candidate = col_a if miss_a > miss_b else col_b
        kept_col = col_b if drop_candidate == col_a else col_a
        seen_corr_drops.add(drop_candidate)

        recs.append(
            make_recommendation(
                rec_id=f"corr__{drop_candidate}",
                scope="column",
                column=drop_candidate,
                step_category="correlation_removal",
                issue=f"High correlation ({corr:.2f}) with '{kept_col}'",
                technique="drop_correlated",
                reason=(
                    f"'{drop_candidate}' and '{kept_col}' have |r| = {corr:.2f} (> 0.90). "
                    "Removing one redundant feature reduces multicollinearity and stabilizes linear weights."
                ),
                confidence="High",
                allowed_options=["drop_correlated", "none"],
                extra={"correlated_with": kept_col, "correlation": corr},
            )
        )

    imbalance = profile.get("target_imbalance")
    if imbalance and imbalance.get("is_imbalanced"):
        ratio = imbalance.get("imbalance_ratio")
        minority = imbalance.get("minority_class", "minority")
        minority_pct = imbalance.get("minority_pct", 0)
        recs.append(
            make_recommendation(
                rec_id="dataset__imbalance",
                scope="dataset",
                column=profile.get("target_column"),
                step_category="imbalance",
                issue=f"Target class imbalance ({ratio}:1)",
                technique="class_weight_balanced",
                reason=(
                    f"Minority class '{minority}' represents {minority_pct}% of rows. "
                    "Use class_weight='balanced' during training or apply SMOTE strictly inside the training split."
                ),
                confidence="Medium",
                allowed_options=["class_weight_balanced", "none"],
            )
        )

    return recs


# Generates ordered per-column recommendations covering drop rules, text-to-number
# parsing, imputation, skewness transforms, outlier capping, encoding, and scaling.
def build_column_recommendations(
    col: dict[str, Any], has_target: bool, task_type: str
) -> tuple[list[dict[str, Any]], bool]:
    """Produce ordered preprocessing recommendations for a single column."""
    recs: list[dict[str, Any]] = []
    name = col["name"]
    missing_pct = col.get("missing_pct", 0.0)
    logical_type = col.get("logical_type", "categorical")
    is_target = col.get("is_target", False)

    # Never drop or feature-scale the target column via feature rules.
    if is_target:
        if missing_pct > 0:
            recs.append(
                make_recommendation(
                    rec_id=f"{name}__target_missing",
                    scope="column",
                    column=name,
                    step_category="target_handling",
                    issue=f"Target has {missing_pct:.1f}% missing labels",
                    technique="none",
                    reason=(
                        "Rows with missing target labels are automatically excluded before supervised training "
                        "rather than imputing synthetic labels."
                    ),
                    confidence="High",
                    allowed_options=["none"],
                )
            )
        return recs, False

    # Rule 1: Drop 100% missing, >40% missing, ID-like, or constant columns.
    if missing_pct >= 100.0:
        recs.append(
            make_recommendation(
                rec_id=f"{name}__drop",
                scope="column",
                column=name,
                step_category="drop",
                issue="100% missing values",
                technique="drop_column",
                reason="Every entry in this column is missing; it carries zero usable signal.",
                confidence="High",
                allowed_options=["drop_column", "none"],
            )
        )
        return recs, True

    if missing_pct > 40.0:
        recs.append(
            make_recommendation(
                rec_id=f"{name}__drop",
                scope="column",
                column=name,
                step_category="drop",
                issue=f"Severe missingness ({missing_pct:.1f}% > 40%)",
                technique="drop_column",
                reason=(
                    f"{missing_pct:.1f}% of values are missing. Imputing more than 40% of a column "
                    "introduces heavy bias; dropping is recommended unless domain-critical."
                ),
                confidence="High",
                allowed_options=["drop_column", "impute_median_indicator" if logical_type == "numeric" else "impute_mode_indicator", "none"],
            )
        )
        return recs, True

    if col.get("is_id_like"):
        recs.append(
            make_recommendation(
                rec_id=f"{name}__drop",
                scope="column",
                column=name,
                step_category="drop",
                issue="ID-like unique identifier",
                technique="drop_column",
                reason=(
                    "High-uniqueness identifier columns cause models to memorize row IDs instead of "
                    "learning generalizable patterns."
                ),
                confidence="High",
                allowed_options=["drop_column", "none"],
            )
        )
        return recs, True

    if col.get("is_constant"):
        recs.append(
            make_recommendation(
                rec_id=f"{name}__drop",
                scope="column",
                column=name,
                step_category="drop",
                issue="Constant value (zero variance)",
                technique="drop_column",
                reason="Only one unique value exists; constant features contribute zero predictive information.",
                confidence="High",
                allowed_options=["drop_column", "none"],
            )
        )
        return recs, True

    # Rule 2: Numbers stored as text -> parse to float first.
    treated_as_numeric = logical_type == "numeric"
    if col.get("numbers_stored_as_text"):
        recs.append(
            make_recommendation(
                rec_id=f"{name}__parse",
                scope="column",
                column=name,
                step_category="type_casting",
                issue=f"{col.get('numeric_text_count', 0)} numbers stored as text",
                technique="parse_numeric",
                reason=(
                    "Numeric values are stored as strings (e.g., currency or commas). Parsing to float "
                    "unlocks numeric imputation, outlier handling, and scaling."
                ),
                confidence="High",
                allowed_options=["parse_numeric", "none"],
            )
        )
        treated_as_numeric = True

    numeric_stats = col.get("numeric_stats") or {}
    skew = numeric_stats.get("skewness")
    outliers = numeric_stats.get("iqr_outlier_count", 0)
    is_non_negative = numeric_stats.get("is_non_negative", False)

    # Rule 3: Missing value imputation (<5% simple, 5-40% impute + missing indicator).
    if 0 < missing_pct < 5.0:
        if treated_as_numeric:
            use_median = (skew is not None and abs(skew) > 1.0) or outliers > 0
            tech = "impute_median" if use_median else "impute_mean"
            reason = (
                f"Low missingness ({missing_pct:.1f}% < 5%) with skew/outliers; median is robust to extreme values."
                if use_median
                else f"Low missingness ({missing_pct:.1f}% < 5%) and symmetric distribution; mean preserves feature average."
            )
            recs.append(
                make_recommendation(
                    rec_id=f"{name}__impute",
                    scope="column",
                    column=name,
                    step_category="imputation",
                    issue=f"Low missingness ({missing_pct:.1f}%)",
                    technique=tech,
                    reason=reason,
                    confidence="High",
                    allowed_options=["impute_median", "impute_mean", "impute_median_indicator", "none"],
                )
            )
        else:
            recs.append(
                make_recommendation(
                    rec_id=f"{name}__impute",
                    scope="column",
                    column=name,
                    step_category="imputation",
                    issue=f"Low missingness ({missing_pct:.1f}%)",
                    technique="impute_mode",
                    reason=f"Low missingness ({missing_pct:.1f}% < 5%); filling with the most frequent category preserves valid labels.",
                    confidence="High",
                    allowed_options=["impute_mode", "impute_mode_indicator", "none"],
                )
            )
    elif 5.0 <= missing_pct <= 40.0:
        if treated_as_numeric:
            recs.append(
                make_recommendation(
                    rec_id=f"{name}__impute",
                    scope="column",
                    column=name,
                    step_category="imputation",
                    issue=f"Moderate missingness ({missing_pct:.1f}%)",
                    technique="impute_median_indicator",
                    reason=(
                        f"Missingness is {missing_pct:.1f}% (5–40%). Median imputation paired with a binary "
                        "missingness indicator lets the model learn whether missingness itself is informative."
                    ),
                    confidence="High",
                    allowed_options=["impute_median_indicator", "impute_median", "impute_mean", "drop_column", "none"],
                )
            )
        else:
            recs.append(
                make_recommendation(
                    rec_id=f"{name}__impute",
                    scope="column",
                    column=name,
                    step_category="imputation",
                    issue=f"Moderate missingness ({missing_pct:.1f}%)",
                    technique="impute_mode_indicator",
                    reason=(
                        f"Missingness is {missing_pct:.1f}% (5–40%). Mode imputation plus a missingness "
                        "indicator preserves sample size while signaling missing entries."
                    ),
                    confidence="High",
                    allowed_options=["impute_mode_indicator", "impute_mode", "drop_column", "none"],
                )
            )

    # Rule 4: Numeric outliers, skewness, and feature scaling.
    if treated_as_numeric:
        if outliers > 0:
            recs.append(
                make_recommendation(
                    rec_id=f"{name}__outliers",
                    scope="column",
                    column=name,
                    step_category="outliers",
                    issue=f"{outliers} IQR outlier(s) detected",
                    technique="iqr_cap",
                    reason=(
                        f"{outliers} values fall outside [Q1 - 1.5*IQR, Q3 + 1.5*IQR]. Capping to IQR fences "
                        "learned on the training split reduces extreme leverage without deleting rows."
                    ),
                    confidence="Medium",
                    allowed_options=["iqr_cap", "none"],
                )
            )

        if skew is not None and abs(skew) > 1.0:
            tech = "log1p_transform" if is_non_negative else "yeo_johnson"
            reason = (
                f"Skewness is {skew:+.2f} (|skew| > 1) and values are non-negative; log1p compresses the long right tail."
                if is_non_negative
                else f"Skewness is {skew:+.2f} (|skew| > 1) with negative/mixed values; Yeo-Johnson PowerTransformer normalizes distribution."
            )
            recs.append(
                make_recommendation(
                    rec_id=f"{name}__skew",
                    scope="column",
                    column=name,
                    step_category="skewness",
                    issue=f"High skewness ({skew:+.2f})",
                    technique=tech,
                    reason=reason,
                    confidence="Medium",
                    allowed_options=["log1p_transform", "yeo_johnson", "none"],
                )
            )

        scaler_tech = "robust_scaler" if (outliers > 0 or (skew is not None and abs(skew) > 1.0)) else "standard_scaler"
        scaler_reason = (
            "RobustScaler uses median and IQR so any residual outliers do not distort feature scale."
            if scaler_tech == "robust_scaler"
            else "StandardScaler centers numeric values to mean 0 and unit variance for linear, SVM, and neural models."
        )
        recs.append(
            make_recommendation(
                rec_id=f"{name}__scale",
                scope="column",
                column=name,
                step_category="scaling",
                issue="Unscaled numeric feature",
                technique=scaler_tech,
                reason=scaler_reason,
                confidence="High",
                allowed_options=["standard_scaler", "robust_scaler", "minmax_scaler", "none"],
            )
        )

    # Rule 5: Categorical encoding (Ordinal, Low-Cardinality One-Hot, High-Cardinality Frequency/Target).
    else:
        ordinal_order = col.get("ordinal_order")
        unique_count = col.get("unique_count", 0)
        if ordinal_order:
            recs.append(
                make_recommendation(
                    rec_id=f"{name}__encode",
                    scope="column",
                    column=name,
                    step_category="encoding",
                    issue=f"Ordered categories detected ({' < '.join(ordinal_order[:4])})",
                    technique="ordinal_encode",
                    reason=(
                        "Detected natural rank ordering among categories. Ordinal encoding preserves rank "
                        "order in a single numeric column."
                    ),
                    confidence="High",
                    allowed_options=["ordinal_encode", "onehot_encode", "none"],
                    extra={"categories": ordinal_order},
                )
            )
        elif unique_count <= 10:
            recs.append(
                make_recommendation(
                    rec_id=f"{name}__encode",
                    scope="column",
                    column=name,
                    step_category="encoding",
                    issue=f"Low-cardinality categorical ({unique_count} unique)",
                    technique="onehot_encode",
                    reason=(
                        f"Only {unique_count} unique categories (<= 10). One-hot encoding prevents models "
                        "from assuming false numeric order between categories."
                    ),
                    confidence="High",
                    allowed_options=["onehot_encode", "frequency_encode", "none"],
                )
            )
        else:
            supports_target = has_target and task_type in {"classification", "regression"}
            options = (
                ["frequency_encode", "target_encode", "onehot_encode", "none"]
                if supports_target
                else ["frequency_encode", "onehot_encode", "none"]
            )
            recs.append(
                make_recommendation(
                    rec_id=f"{name}__encode",
                    scope="column",
                    column=name,
                    step_category="encoding",
                    issue=f"High-cardinality categorical ({unique_count} unique > 10)",
                    technique="frequency_encode",
                    reason=(
                        f"{unique_count} unique categories would explode dimensionality under one-hot encoding. "
                        "Frequency encoding (or train-only Target encoding) keeps feature space compact."
                    ),
                    confidence="Medium",
                    allowed_options=options,
                )
            )

    return recs, False


# Main Phase 2 recommendation entry point: combines per-column and dataset-level
# rules into an ordered action plan that the user can review and customize.
def generate_recommendations(profile: dict[str, Any]) -> list[dict[str, Any]]:
    """Generate explainable preprocessing recommendations from a dataset profile."""
    has_target = bool(profile.get("target_column"))
    task_type = profile.get("task_type", "none")

    all_recs: list[dict[str, Any]] = []
    dropped_columns: set[str] = set()

    for col in profile.get("columns", []):
        col_recs, was_dropped = build_column_recommendations(col, has_target, task_type)
        all_recs.extend(col_recs)
        if was_dropped:
            dropped_columns.add(col["name"])

    dataset_recs = build_dataset_level_recommendations(profile, dropped_columns)
    corr_dropped_cols = {
        r["column"]
        for r in dataset_recs
        if r.get("recommended_technique") == "drop_correlated" and r.get("column")
    }
    filtered_col_recs = [
        r for r in all_recs if r.get("column") not in corr_dropped_cols
    ]
    return dataset_recs + filtered_col_recs


# Merges user approvals/rejections/overrides submitted from the UI into the stored
# recommendation objects, strictly whitelisting values against allowed_options.
def apply_user_decisions(
    recommendations: list[dict[str, Any]], decisions: dict[str, Any]
) -> list[dict[str, Any]]:
    """Update recommendation statuses and selected techniques based on validated user input."""
    if not isinstance(decisions, dict):
        return [dict(r) for r in recommendations]

    updated: list[dict[str, Any]] = []
    for rec in recommendations:
        rec_copy = dict(rec)
        decision = decisions.get(rec["id"])
        if isinstance(decision, dict):
            allowed_values = {opt["value"] for opt in rec.get("allowed_options", [])}
            status = str(decision.get("status", "accepted"))
            raw_selected = str(
                decision.get("selected_technique", rec["recommended_technique"])
            )
            selected = (
                raw_selected
                if raw_selected in allowed_values
                else rec["recommended_technique"]
            )
            if status == "rejected" or selected == "none":
                rec_copy["status"] = "rejected"
                rec_copy["selected_technique"] = "none"
            elif selected != rec["recommended_technique"]:
                rec_copy["status"] = "modified"
                rec_copy["selected_technique"] = selected
            else:
                rec_copy["status"] = "accepted"
                rec_copy["selected_technique"] = selected
        updated.append(rec_copy)
    return updated
