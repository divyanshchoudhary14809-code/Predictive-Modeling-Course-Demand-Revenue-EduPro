# Predictive Modeling for Course Demand and Revenue Forecasting on EduPro

## Project overview

EduPro uses historical course and transaction records to estimate course demand and gross revenue. The Streamlit dashboard includes course performance, category revenue, out-of-fold model metrics, descriptive business insights and an interactive forecast form.

## Dataset

- `data/courses.csv`: course category, type, level, price, duration and rating.
- `data/transactions.csv`: enrollment transactions and recorded transaction amounts.
- `data/teachers.csv`: instructor information retained as supporting project data.

The current repository sample contains 20 course records and 30 transactions. This is a demonstration-sized dataset, not enough to establish production-grade predictive performance.

## Modeling approach

- Enrollment is modeled with a Random Forest regressor.
- Course category, course type and course level are one-hot encoded. Numeric inputs are passed through; feature scaling is not required for a Random Forest.
- `min_samples_leaf=3` regularizes the model for this small sample.
- Model metrics are generated using shuffled 5-fold cross-validation and out-of-fold predictions, rather than reporting training-set scores.
- Revenue is estimated as expected enrollments multiplied by the proposed course price. In the supplied data, transaction amounts match the listed course prices. The dashboard states this full-price assumption explicitly.

The dashboard reports R², MAE and RMSE for enrollment and revenue. A low or negative R² is shown transparently; it is not hidden or described as strong performance.

## Business insights

The dashboard calculates category-level revenue and enrollment leaders directly from the current source data. These are descriptive summaries, not causal conclusions. Use them to identify areas for further investigation, not as proof that price or category caused demand.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The dashboard trains and validates the enrollment model from the current CSV files at runtime. It does not depend on stale model pickle files or silently switch to a hand-written demo formula.

## Improving forecast reliability

Add more course records and transaction history across different seasons, price points and learner segments. Useful future fields include page visits, leads, marketing spend, discounts, refunds, course launch date and campaign source. Re-run validation after collecting more data before using forecasts for budget or staffing decisions.
