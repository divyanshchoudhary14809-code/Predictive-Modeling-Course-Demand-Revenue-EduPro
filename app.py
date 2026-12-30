import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="EduPro Forecasting Dashboard", layout="wide")
st.title("📊 EduPro Course Demand & Revenue Dashboard")

# Resolve paths relative to this file so local and Streamlit Cloud runs behave alike.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")

# Load source data.
try:
    courses = pd.read_csv(os.path.join(DATA_DIR, "courses.csv"))
    teachers = pd.read_csv(os.path.join(DATA_DIR, "teachers.csv"))
    transactions = pd.read_csv(os.path.join(DATA_DIR, "transactions.csv"))
except Exception as exc:
    st.error(f"Error loading CSV files: {type(exc).__name__}: {exc}")
    st.stop()

# Aggregate course performance.
course_summary = transactions.groupby("CourseID").agg(
    Enrollment_Count=("TransactionID", "count"),
    Total_Revenue=("Amount", "sum"),
).reset_index()

df = courses.merge(course_summary, on="CourseID", how="left")
df[["Enrollment_Count", "Total_Revenue"]] = df[
    ["Enrollment_Count", "Total_Revenue"]
].fillna(0)

st.subheader("📌 Course Performance Overview")
st.dataframe(df, use_container_width=True)

st.subheader("📊 Category-Level Revenue")
category_revenue = df.groupby("CourseCategory")["Total_Revenue"].sum()
st.bar_chart(category_revenue)

# Cache the model objects across Streamlit reruns.
@st.cache_resource
def load_models(model_dir):
    filenames = {
        "enrollment_model": "enrollment_model.pkl",
        "revenue_model": "revenue_model.pkl",
        "le_category": "le_category.pkl",
        "le_level": "le_level.pkl",
        "le_type": "le_type.pkl",
    }

    missing = [
        filename
        for filename in filenames.values()
        if not os.path.isfile(os.path.join(model_dir, filename))
    ]
    if missing:
        raise FileNotFoundError(
            "Required model file(s) missing from models/: " + ", ".join(missing)
        )

    return {
        name: joblib.load(os.path.join(model_dir, filename))
        for name, filename in filenames.items()
    }


models_loaded = False
try:
    model_bundle = load_models(MODEL_DIR)
    enrollment_model = model_bundle["enrollment_model"]
    revenue_model = model_bundle["revenue_model"]
    le_category = model_bundle["le_category"]
    le_level = model_bundle["le_level"]
    le_type = model_bundle["le_type"]
    models_loaded = True
    st.success("Trained ML models loaded successfully.")
except Exception as exc:
    st.warning("⚠ ML models could not be loaded. Running in demo mode.")
    with st.expander("Model loading details"):
        st.code(f"{type(exc).__name__}: {exc}")

st.subheader("🔮 Predict Enrollment & Revenue")

price = st.number_input("Course Price", min_value=1000, max_value=10000, value=3000)
duration = st.number_input(
    "Course Duration (days)", min_value=10, max_value=90, value=30
)
rating = st.slider("Course Rating", min_value=1.0, max_value=5.0, value=4.5)

category_input = st.selectbox(
    "Course Category", sorted(courses["CourseCategory"].dropna().unique())
)
level_input = st.selectbox(
    "Course Level", sorted(courses["CourseLevel"].dropna().unique())
)
type_input = st.selectbox(
    "Course Type", sorted(courses["CourseType"].dropna().unique())
)

if models_loaded:
    try:
        category_encoded = le_category.transform([category_input])[0]
        level_encoded = le_level.transform([level_input])[0]
        type_encoded = le_type.transform([type_input])[0]

        input_data = pd.DataFrame(
            [[
                category_encoded,
                type_encoded,
                level_encoded,
                price,
                duration,
                rating,
            ]],
            columns=[
                "CourseCategory",
                "CourseType",
                "CourseLevel",
                "CoursePrice",
                "CourseDuration",
                "CourseRating",
            ],
        )

        predicted_enrollment = enrollment_model.predict(input_data)[0]
        predicted_revenue = revenue_model.predict(input_data)[0]

        st.success(f"📈 Predicted Enrollment: {int(round(predicted_enrollment))}")
        st.success(f"💰 Predicted Revenue: ₹ {int(round(predicted_revenue))}")
    except Exception as exc:
        st.error(f"Prediction error: {type(exc).__name__}: {exc}")
else:
    predicted_enrollment = int((5 - rating) * 10 + (10000 - price) / 500)
    predicted_revenue = predicted_enrollment * price

    st.info("Running in demo mode because the trained ML models are unavailable.")
    st.success(f"📈 Estimated Enrollment: {predicted_enrollment}")
    st.success(f"💰 Estimated Revenue: ₹ {predicted_revenue}")
