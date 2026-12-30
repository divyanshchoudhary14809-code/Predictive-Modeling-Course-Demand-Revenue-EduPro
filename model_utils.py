"""Training and validation utilities for the EduPro forecasting dashboard."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

CATEGORICAL_FEATURES = ["CourseCategory", "CourseType", "CourseLevel"]
NUMERIC_FEATURES = ["CoursePrice", "CourseDuration", "CourseRating"]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def build_enrollment_model() -> Pipeline:
    """Build a model that treats course labels as categories, not ordinal numbers."""
    preprocessing = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("numeric", "passthrough", NUMERIC_FEATURES),
        ]
    )
    regressor = RandomForestRegressor(
        n_estimators=400,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
    )
    return Pipeline([("preprocessing", preprocessing), ("regressor", regressor)])


def _metric_pack(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)),
    }


def train_and_evaluate(course_frame: pd.DataFrame):
    """Validate with out-of-fold predictions, then fit the final model on all rows.

    Revenue forecasts are derived as expected enrollments multiplied by the
    proposed course price. In the supplied data, transaction amounts match
    each course's listed price.
    """
    if len(course_frame) < 5:
        raise ValueError("At least five course records are required for 5-fold validation.")

    required = FEATURES + ["Enrollment_Count", "Total_Revenue"]
    missing = [column for column in required if column not in course_frame.columns]
    if missing:
        raise ValueError("Training data is missing required columns: " + ", ".join(missing))

    training = course_frame.dropna(subset=required).copy()
    if len(training) < 5:
        raise ValueError("At least five complete course records are required for training.")

    X = training[FEATURES]
    y_enrollment = training["Enrollment_Count"].astype(float).to_numpy()
    actual_revenue = training["Total_Revenue"].astype(float).to_numpy()
    course_prices = training["CoursePrice"].astype(float).to_numpy()

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    enrollment_oof = cross_val_predict(build_enrollment_model(), X, y_enrollment, cv=cv)
    revenue_oof = np.maximum(enrollment_oof, 0) * course_prices

    metrics = {
        "enrollment": _metric_pack(y_enrollment, enrollment_oof),
        "revenue": _metric_pack(actual_revenue, revenue_oof),
        "validation": "5-fold shuffled cross-validation",
        "course_count": int(len(training)),
        "transaction_count": int(training["Enrollment_Count"].sum()),
    }

    final_model = build_enrollment_model()
    final_model.fit(X, y_enrollment)
    predictions = {
        "enrollment_oof": enrollment_oof,
        "revenue_oof": revenue_oof,
        "actual_enrollment": y_enrollment,
        "actual_revenue": actual_revenue,
    }
    return final_model, metrics, predictions
