import statsmodels.api as sm
import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# ---------------------------------------------------
# PAGE SETTINGS
# ---------------------------------------------------
st.set_page_config(page_title="Air Quality & Health Dashboard", layout="wide")

st.title("🌍 Air Quality & Health Analysis Dashboard")

# ---------------------------------------------------
# LOAD DATA
# ---------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("air_quality_health_dataset.csv")
    df['date'] = pd.to_datetime(df['date'])
    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month
    return df

df = load_data()

# ---------------------------------------------------
# SIDEBAR MENU
# ---------------------------------------------------
menu = st.sidebar.selectbox(
    "📌 Navigation Menu",
    ["Home", "Visualizations", "Model Training", "Predictions", "Feature Importance"]
)

# REGION FILTER (Common for all pages)
st.sidebar.header("Filters")
region = st.sidebar.selectbox("Select Region", options=["All"] + sorted(df["region"].unique()))

if region != "All":
    df = df[df["region"] == region]

# ---------------------------------------------------
# HOME PAGE
# ---------------------------------------------------
if menu == "Home":
    st.subheader("📋 Dataset Preview")
    st.dataframe(df.head(), use_container_width=True)

    st.write("### Dataset Information")
    st.write(df.describe())

    st.write("### Total Records:", len(df))


# ---------------------------------------------------
# VISUALIZATIONS PAGE
# ---------------------------------------------------
elif menu == "Visualizations":

    st.subheader("📊 Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(12, 8))
    sns.heatmap(df.corr(numeric_only=True), cmap="coolwarm", ax=ax)
    st.pyplot(fig)

    st.subheader("🌫️ AQI Over Time")
    st.line_chart(df.set_index("date")["AQI"])

    st.subheader("🏥 Hospital Visits Over Time")
    st.area_chart(df.set_index("date")["hospital_visits"])

    st.subheader("📈 Respiratory Admissions vs AQI")
    fig1 = px.scatter(
        df,
        x="AQI",
        y="respiratory_admissions",
        color="region",
        trendline="ols",
        title="Respiratory Admissions vs AQI"
    )
    st.plotly_chart(fig1, use_container_width=True)

    st.subheader("📦 Admissions by Region")
    fig2 = px.box(df, x="region", y="respiratory_admissions", color="region")
    st.plotly_chart(fig2, use_container_width=True)


# ---------------------------------------------------
# MODEL TRAINING PAGE
# ---------------------------------------------------
elif menu == "Model Training":

    st.subheader("🤖 Train Machine Learning Model")

    X = df.drop(columns=["date", "region", "respiratory_admissions"])
    y = df["respiratory_admissions"]

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train model
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Predict
    y_pred = model.predict(X_test)

    # Evaluation
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    st.success("Model trained successfully!")
    st.write(f"### MAE: {mae:.2f}")
    st.write(f"### R² Score: {r2:.2f}")

    # Save model in session_state for prediction page
    st.session_state["model"] = model
    st.session_state["features"] = X.columns.tolist()
    st.session_state["df"] = df


# ---------------------------------------------------
# FEATURE IMPORTANCE PAGE
# ---------------------------------------------------
elif menu == "Feature Importance":

    if "model" not in st.session_state:
        st.warning("Please train the model first.")
    else:
        model = st.session_state["model"]
        features = st.session_state["features"]

        st.subheader("🧠 Feature Importance")

        importance_df = pd.DataFrame({
            "Feature": features,
            "Importance": model.feature_importances_
        }).sort_values(by="Importance", ascending=False)

        fig3 = px.bar(
            importance_df,
            x="Importance",
            y="Feature",
            orientation="h",
            title="Feature Importance"
        )
        st.plotly_chart(fig3, use_container_width=True)


# ---------------------------------------------------
# PREDICTION PAGE
# ---------------------------------------------------
elif menu == "Predictions":

    if "model" not in st.session_state:
        st.warning("⚠️ Please train the model first from the 'Model Training' page.")
    else:
        model = st.session_state["model"]
        features = st.session_state["features"]
        df = st.session_state["df"]

        st.subheader("🔮 Predict Respiratory Admissions")

        user_input = {}

        # Create sliders for each feature
        for feature in features:
            user_input[feature] = st.slider(
                feature,
                min_value=float(df[feature].min()),
                max_value=float(df[feature].max()),
                value=float(df[feature].mean())
            )

        input_df = pd.DataFrame([user_input])

        if st.button("Predict"):
            pred_value = model.predict(input_df)[0]

            st.success(f"### ✅ Predicted Respiratory Admissions: {pred_value:.2f}")

            # Chart
            fig_pred = px.bar(
                x=["Predicted Admissions"],
                y=[pred_value],
                title="Prediction Result",
                labels={"x": "", "y": "Predicted Value"}
            )
            st.plotly_chart(fig_pred, use_container_width=True)
