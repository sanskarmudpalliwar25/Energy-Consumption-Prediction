import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error

st.set_page_config(page_title="Energy Consumption Prediction", page_icon="⚡", layout="wide")

st.title("⚡ Energy Consumption Prediction App")
st.write("Upload your energy dataset to visualize, predict consumption, and get improvement suggestions.")

uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])

def detect_datetime_cols(df):
    return [c for c in df.columns if any(k in c.lower() for k in ["date", "time", "timestamp"])]

def summary_checks(original_df, processed_df):
    checks = {}
    checks['n_rows'] = original_df.shape[0]
    checks['n_cols'] = original_df.shape[1]
    checks['missing_counts'] = original_df.isnull().sum().to_dict()
    checks['missing_ratio'] = original_df.isnull().mean().mean()
    checks['n_categorical'] = original_df.select_dtypes(include=['object']).shape[1]
    checks['datetime_cols'] = detect_datetime_cols(original_df)
    checks['numeric_cols_after'] = processed_df.select_dtypes(include=[np.number]).shape[1]
    return checks

def generate_suggestions(checks, mae, rmse, model=None, X=None):
    suggestions = []

    # Basic dataset suggestions
    if checks['n_rows'] < 500:
        suggestions.append("Add more historical data — models often improve significantly with more rows (aim for hundreds to thousands of rows).")
    else:
        suggestions.append("Dataset size looks reasonable for a baseline model.")

    if checks['missing_ratio'] > 0.05:
        suggestions.append("High proportion of missing values detected — handle missing data (imputation, forward-fill for time series, or drop columns with very high missingness).")

    if checks['n_categorical'] > 0:
        suggestions.append("Encode categorical features robustly (one-hot for low-cardinality, target or ordinal encoding for higher cardinality).")

    # Datetime advice
    if checks['datetime_cols']:
        suggestions.append("Detected datetime columns — extract time features (year/month/day/hour/weekday) or consider time-series models like LSTM/Prophet for better temporal modeling.")

    # Feature engineering
    suggestions.append("Perform feature engineering: create lag features, rolling means, temperature/humidity interactions, or domain features (peak/off-peak flags).")

    # Model performance checks
    if mae is None or rmse is None:
        suggestions.append("No model metrics available yet — ensure target is numeric and the model trains successfully.")
    else:
        suggestions.append(f"Model baseline metrics — MAE: {mae:.2f}, RMSE: {rmse:.2f}. Use these as a baseline when you try more advanced models.")
        # heuristic thresholds (these are generic; adjust per dataset)
        if rmse > max(1.0, 0.2 * abs(mae + 1e-9)):  # not a strict rule; illustrative
            suggestions.append("RMSE seems relatively high — try hyperparameter tuning (GridSearchCV / RandomizedSearchCV), cross-validation, or a more suitable model.")
        else:
            suggestions.append("Model error is within a reasonable baseline — try further improvements via feature engineering and tuning.")

    # Feature importance advice
    if model is not None and X is not None:
        try:
            importances = model.feature_importances_
            top_idx = np.argsort(importances)[::-1][:5]
            top_features = [X.columns[i] for i in top_idx]
            suggestions.append("Top features (from this RandomForest): " + ", ".join(top_features))
            suggestions.append("If some features have very low importance, consider removing them to reduce noise and speed up training.")
        except Exception:
            pass

    # Scaling & advanced techniques
    suggestions.append("Try scaling numeric features (StandardScaler/MinMax) if you use distance-based models.")
    suggestions.append("Use cross-validation to get reliable estimates and reduce overfitting (K-Fold or TimeSeriesSplit for temporal data).")
    suggestions.append("Experiment with ensembles (XGBoost/LightGBM) and deep-learning (LSTM) for time-series forecasting.")
    suggestions.append("Use explainability tools (SHAP) to understand model decisions and validate important features.")
    suggestions.append("Deploy the model and monitor live predictions; add alerts for anomalies/unexpected spikes.")

    return suggestions

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
    st.subheader("📊 Data Preview")
    st.dataframe(data.head())

    # Keep original for checks
    original = data.copy()

    # Basic preprocessing: encode object columns so model doesn't error
    df = data.copy()
    for col in df.columns:
        if df[col].dtype == 'object':
            try:
                # Try converting to datetime first
                df[col] = pd.to_datetime(df[col])
            except Exception:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))

    # Convert any datetime columns into numeric timestamps (simple)
    for col in df.columns:
        if np.issubdtype(df[col].dtype, np.datetime64):
            df[col + "_year"] = df[col].dt.year
            df[col + "_month"] = df[col].dt.month
            df[col + "_day"] = df[col].dt.day
            df[col + "_hour"] = df[col].dt.hour
            df[col + "_weekday"] = df[col].dt.weekday
            df[col] = df[col].astype('int64') // 10**9  # unix timestamp

    # Show quick dataset info
    st.subheader("Dataset Info")
    st.write(f"Rows: {original.shape[0]}  —  Columns: {original.shape[1]}")
    st.write("Missing values per column:")
    st.write(original.isnull().sum())

    # Visualization (plot first numeric column if available)
    numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
    if len(numeric_cols) >= 2:
        st.subheader("📈 Energy Usage Visualization")
        st.line_chart(df[numeric_cols[1]])
    else:
        st.warning("Not enough numeric columns for visualization.")

    # Machine Learning
    if len(df.columns) >= 2:
        X = df.iloc[:, :-1]
        y = df.iloc[:, -1]

        # Ensure target is numeric
        if y.dtype == "O":
            le = LabelEncoder()
            y = le.fit_transform(y)

        # Train/test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        model = RandomForestRegressor(n_estimators=100, random_state=42)
        try:
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            mae = mean_absolute_error(y_test, preds)
            rmse = mean_squared_error(y_test, preds, squared=False)

            st.subheader("🔮 Prediction Example & Metrics")
            st.write(f"Sample Prediction: {preds[0]:.2f}")
            st.write(f"MAE: {mae:.2f}    RMSE: {rmse:.2f}")

            # Feature importances
            try:
                fi = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
                st.subheader("Feature Importances (top 10)")
                st.bar_chart(fi.head(10))
            except Exception:
                pass

            # Generate suggestions based on checks & metrics
            checks = summary_checks(original, df)
            suggestions = generate_suggestions(checks, mae, rmse, model=model, X=X)
            st.subheader("💡 Suggestions to improve model efficiency & accuracy")
            for s in suggestions:
                st.markdown(f"- {s}")

            # Optional: let user request a short action-plan
            if st.button("Show 5-step action plan"):
                plan = [
                    "1) Clean data: handle missing values and correct data types.",
                    "2) Feature engineering: add lags, rolling stats, and time features.",
                    "3) Try stronger models: XGBoost/LightGBM and tune hyperparameters with CV.",
                    "4) If time-series: try LSTM or Prophet and use TimeSeriesSplit.",
                    "5) Monitor & iterate: deploy, collect new data, and retrain periodically."
                ]
                st.subheader("✅ 5-step Action Plan")
                for p in plan:
                    st.write(p)

        except Exception as e:
            st.error(f"Error training or predicting model: {e}")
            mae = rmse = None
            checks = summary_checks(original, df)
            suggestions = generate_suggestions(checks, mae, rmse)
            st.subheader("💡 Suggestions to improve model efficiency & accuracy")
            for s in suggestions:
                st.markdown(f"- {s}")
    else:
        st.error("Dataset must have at least 2 columns (features + target).")
else:
    st.info("Upload your CSV to start. Tip: ensure the last column is the target (consumption) or select a numeric target column in future improved versions.")