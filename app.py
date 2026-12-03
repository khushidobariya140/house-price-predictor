import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="wide")
st.title("🏠 House Price Predictor")
st.write("Train a regression model on sample housing data and predict a house's price.")

CITY_FACTOR = {"Tier 1 (Metro)": 1.6, "Tier 2 (City)": 1.2, "Tier 3 (Town)": 0.9}


@st.cache_data
def make_data(n: int = 1500) -> pd.DataFrame:
    """Synthetic housing data with realistic relationships + noise."""
    rng = np.random.default_rng(42)
    area = rng.integers(500, 4000, n)
    bedrooms = np.clip((area / 700 + rng.normal(0, 0.6, n)).round(), 1, 6).astype(int)
    bathrooms = np.clip((bedrooms - rng.integers(0, 2, n)), 1, 5)
    age = rng.integers(0, 40, n)
    parking = rng.integers(0, 3, n)
    city = rng.choice(list(CITY_FACTOR), n, p=[0.3, 0.4, 0.3])
    base = (
        area * 80
        + bedrooms * 4000
        + bathrooms * 3000
        + parking * 5000
        - age * 800
    )
    price = base * pd.Series(city).map(CITY_FACTOR).values
    price = price * rng.normal(1, 0.05, n)  # noise
    return pd.DataFrame(
        {
            "area_sqft": area,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "age_years": age,
            "parking": parking,
            "city_tier": city,
            "price": price.round(0),
        }
    )


df = make_data()
X = pd.get_dummies(df.drop(columns="price"), columns=["city_tier"])
y = df["price"]

# ---- Sidebar ----
st.sidebar.header("Model settings")
currency = st.sidebar.selectbox("Currency symbol", ["$", "₹", "€", "£"])
model_name = st.sidebar.selectbox(
    "Algorithm", ["Random Forest", "Gradient Boosting", "Linear Regression"]
)
test_size = st.sidebar.slider("Test size", 0.1, 0.4, 0.2, 0.05)

if model_name == "Random Forest":
    n_trees = st.sidebar.slider("Trees", 50, 300, 150, 50)
    model = RandomForestRegressor(n_estimators=n_trees, random_state=42)
elif model_name == "Gradient Boosting":
    lr = st.sidebar.slider("Learning rate", 0.01, 0.5, 0.1)
    model = GradientBoostingRegressor(learning_rate=lr, random_state=42)
else:
    model = LinearRegression()


@st.cache_resource
def train(_model, name, test_size, params_key):
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=42)
    _model.fit(X_tr, y_tr)
    return _model, X_te, y_te


params_key = str(model.get_params())
model, X_test, y_test = train(model, model_name, test_size, params_key)
preds = model.predict(X_test)
r2 = r2_score(y_test, preds)
mae = mean_absolute_error(y_test, preds)

tab1, tab2, tab3 = st.tabs(["🔮 Predict", "📈 Model performance", "📁 Data"])

# ---- Predict ----
with tab1:
    st.subheader("Enter house details")
    c1, c2, c3 = st.columns(3)
    area = c1.number_input("Area (sq ft)", 300, 6000, 1500, step=50)
    bedrooms = c2.slider("Bedrooms", 1, 6, 3)
    bathrooms = c3.slider("Bathrooms", 1, 5, 2)
    c4, c5, c6 = st.columns(3)
    age = c4.slider("House age (years)", 0, 50, 10)
    parking = c5.slider("Parking spots", 0, 3, 1)
    city = c6.selectbox("City tier", list(CITY_FACTOR))

    row = pd.DataFrame(
        [{"area_sqft": area, "bedrooms": bedrooms, "bathrooms": bathrooms,
          "age_years": age, "parking": parking, "city_tier": city}]
    )
    row = pd.get_dummies(row, columns=["city_tier"]).reindex(columns=X.columns, fill_value=0)

    if st.button("Predict price", type="primary"):
        price = model.predict(row)[0]
        st.success(f"Estimated price: **{currency}{price:,.0f}**")
        st.caption(f"Typical error of this model: about ±{currency}{mae:,.0f}")
        st.metric("Price per sq ft", f"{currency}{price / area:,.1f}")

# ---- Performance ----
with tab2:
    st.subheader(f"{model_name} performance")
    m1, m2, m3 = st.columns(3)
    m1.metric("R² score", f"{r2:.3f}")
    m2.metric("Mean absolute error", f"{currency}{mae:,.0f}")
    m3.metric("Test samples", len(y_test))

    st.write("**Actual vs predicted price**")
    st.scatter_chart(pd.DataFrame({"Actual": y_test.values, "Predicted": preds}),
                     x="Actual", y="Predicted")

    if hasattr(model, "feature_importances_"):
        st.write("**Feature importance**")
        st.bar_chart(pd.Series(model.feature_importances_, index=X.columns))
    elif hasattr(model, "coef_"):
        st.write("**Model coefficients**")
        st.bar_chart(pd.Series(model.coef_, index=X.columns))

# ---- Data ----
with tab3:
    st.subheader("Sample dataset")
    st.dataframe(df, width="stretch")
    st.write("**Average price by city tier**")
    st.bar_chart(df.groupby("city_tier")["price"].mean())
    st.write("**Area vs price**")
    st.scatter_chart(df, x="area_sqft", y="price", color="city_tier")
    st.download_button("Download dataset", df.to_csv(index=False).encode(),
                       "house_data.csv", "text/csv")
