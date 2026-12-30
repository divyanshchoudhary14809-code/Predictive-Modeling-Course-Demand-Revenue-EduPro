import os

import numpy as np
import pandas as pd
import streamlit as st

from model_utils import FEATURES, train_and_evaluate

st.set_page_config(page_title="EduPro Forecasting Dashboard", layout="wide")
st.title("📊 EduPro Course Demand & Revenue Dashboard")
st.caption("Course demand and revenue estimates based on the supplied historical course and transaction data.")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")


@st.cache_data
def load_data(data_dir):
    courses = pd.read_csv(os.path.join(data_dir, "courses.csv"))
    transactions = pd.read_csv(os.path.join(data_dir, "transactions.csv"))
    summary = transactions.groupby("CourseID").agg(
        Enrollment_Count=("TransactionID", "count"),
        Total_Revenue=("Amount", "sum"),
    ).reset_index()
    frame = courses.merge(summary, on="CourseID", how="left")
    frame[["Enrollment_Count", "Total_Revenue"]] = frame[
        ["Enrollment_Count", "Total_Revenue"]
    ].fillna(0)
    return courses, transactions, frame


@st.cache_resource
def get_trained_model(course_frame):
    return train_and_evaluate(course_frame)


try:
    courses, transactions, df = load_data(DATA_DIR)
    model, metrics, validation_predictions = get_trained_model(df)
except Exception as exc:
    st.error(f"Data or model preparation failed: {type(exc).__name__}: {exc}")
    st.stop()

st.subheader("📌 Course Performance Overview")
st.dataframe(df, use_container_width=True)

summary_cols = st.columns(3)
summary_cols[0].metric("Courses in dataset", f"{len(df):,}")
summary_cols[1].metric("Historical transactions", f"{len(transactions):,}")
summary_cols[2].metric("Average enrollments / course", f"{df['Enrollment_Count'].mean():.1f}")

st.subheader("📊 Category-Level Revenue")
category_revenue = df.groupby("CourseCategory")["Total_Revenue"].sum().sort_values(ascending=False)
st.bar_chart(category_revenue)

st.subheader("📈 Model Performance")
st.caption(
    f"Validation: {metrics['validation']} across {metrics['course_count']} course records. "
    "Metrics are calculated from out-of-fold predictions, not the training predictions."
)

metric_left, metric_right = st.columns(2)
with metric_left:
    st.markdown("**Enrollment model**")
    cols = st.columns(3)
    cols[0].metric("R²", f"{metrics['enrollment']['r2']:.2f}")
    cols[1].metric("MAE", f"{metrics['enrollment']['mae']:.2f} learners")
    cols[2].metric("RMSE", f"{metrics['enrollment']['rmse']:.2f} learners")
with metric_right:
    st.markdown("**Revenue forecast**")
    cols = st.columns(3)
    cols[0].metric("R²", f"{metrics['revenue']['r2']:.2f}")
    cols[1].metric("MAE", f"₹{metrics['revenue']['mae']:,.0f}")
    cols[2].metric("RMSE", f"₹{metrics['revenue']['rmse']:,.0f}")

if metrics["enrollment"]["r2"] < 0 or metrics["revenue"]["r2"] < 0:
    st.warning(
        "At least one validation R² is below zero. The current sample is too small "
        "to support dependable business forecasts; treat these outputs as exploratory estimates, "
        "not as committed targets."
    )
else:
    st.info(
        "Validation metrics use a small historical sample. Collect more course and transaction "
        "records before using forecasts for budget or staffing commitments."
    )

st.subheader("💡 Business Insights")
top_revenue_category = category_revenue.index[0]
lowest_revenue_category = category_revenue.index[-1]
category_enrollments = df.groupby("CourseCategory")["Enrollment_Count"].sum().sort_values(ascending=False)
top_enrollment_category = category_enrollments.index[0]

insight_a, insight_b, insight_c = st.columns(3)
insight_a.metric("Highest revenue category", str(top_revenue_category), f"₹{category_revenue.iloc[0]:,.0f}")
insight_b.metric("Highest enrollment category", str(top_enrollment_category), f"{category_enrollments.iloc[0]:,.0f} enrollments")
insight_c.metric("Lowest revenue category", str(lowest_revenue_category), f"₹{category_revenue.iloc[-1]:,.0f}")

st.markdown(
    f"- **Revenue leader:** {top_revenue_category} currently contributes the most recorded revenue. "
    f"**{lowest_revenue_category}** contributes the least, so review its reach, pricing and course positioning "
    "before making expansion decisions.\n"
    f"- **Demand leader:** {top_enrollment_category} has the highest recorded enrollment count. "
    "Compare its course mix and learner feedback with lower-volume categories to identify patterns worth testing.\n"
    "- **Data quality:** these are descriptive historical patterns, not evidence that a category or price caused higher demand."
)

st.subheader("🔮 Predict Enrollment & Revenue")
st.caption(
    "The model returns an expected enrollment value. Fractional values are intentional; "
    "the app does not round every forecast down to a low whole-number count."
)

with st.form("prediction_form"):
    price = st.number_input("Proposed Course Price (₹)", min_value=1000, max_value=10000, value=3000, step=100)
    duration = st.number_input("Course Duration (days)", min_value=10, max_value=90, value=30, step=5)
    rating = st.slider("Course Rating", min_value=1.0, max_value=5.0, value=4.5, step=0.1)
    category_input = st.selectbox("Course Category", sorted(courses["CourseCategory"].dropna().unique()))
    level_input = st.selectbox("Course Level", sorted(courses["CourseLevel"].dropna().unique()))
    type_input = st.selectbox("Course Type", sorted(courses["CourseType"].dropna().unique()))
    submitted = st.form_submit_button("Predict enrollment & revenue", type="primary")

if submitted:
    input_data = pd.DataFrame(
        [[category_input, type_input, level_input, price, duration, rating]],
        columns=FEATURES,
    )
    try:
        expected_enrollment = max(0.0, float(model.predict(input_data)[0]))
        expected_revenue = expected_enrollment * float(price)
        planning_headcount = int(np.ceil(expected_enrollment))

        result_a, result_b = st.columns(2)
        result_a.metric("Expected enrollment", f"{expected_enrollment:.2f} learners")
        result_b.metric("Estimated gross revenue", f"₹{expected_revenue:,.0f}")
        st.caption(
            f"Planning reference: allow capacity for about {planning_headcount} learner(s). "
            "This is the model estimate rounded up for capacity planning, not a guaranteed enrollment count."
        )
        st.info(
            "Revenue is estimated as expected enrollment × proposed course price. "
            "This assumes each enrollment pays the full listed price and excludes discounts, refunds, taxes and fees."
        )
    except Exception as exc:
        st.error(f"Prediction failed: {type(exc).__name__}: {exc}")

st.divider()
st.caption(
    "Model note: Random Forest does not require feature scaling. Course category, type and level are "
    "one-hot encoded so their names are not treated as ordered numbers. The current dataset has "
    f"{len(df)} course rows and {len(transactions)} transactions; collect a larger, more varied dataset "
    "for stronger validation."
)
