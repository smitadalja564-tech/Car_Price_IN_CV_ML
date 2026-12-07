import streamlit as st
import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

st.title("Car Price Regression")

df = pd.read_csv("car_price_dataset.csv")

model_name = st.sidebar.selectbox("Model", ["Linear Regression", "Ridge", "Lasso", "KNN", "Random Forest"])
search = st.sidebar.selectbox("Search Method", ["GridSearchCV", "RandomizedSearchCV"])
train = st.sidebar.button("Train Model")

if train:
    data = df.drop("Car_ID", axis=1)
    y = data["Price"]
    X = pd.get_dummies(data.drop("Price", axis=1), drop_first=True)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    sc = StandardScaler()
    X_train = sc.fit_transform(X_train)
    X_test = sc.transform(X_test)

    if model_name == "Linear Regression":
        model = LinearRegression()
        params = {"fit_intercept": [True, False]}
    elif model_name == "Ridge":
        model = Ridge()
        params = {"alpha": [0.01, 0.1, 1, 10, 100, 1000]}
    elif model_name == "Lasso":
        model = Lasso(max_iter=10000)
        params = {"alpha": [0.01, 0.1, 1, 10, 100, 1000]}
    elif model_name == "KNN":
        model = KNeighborsRegressor()
        params = {"n_neighbors": [3, 5, 7, 9, 11], "weights": ["uniform", "distance"]}
    else:
        model = RandomForestRegressor(random_state=42)
        params = {"n_estimators": [50, 100, 200], "max_depth": [5, 10, None], "min_samples_split": [2, 5, 10]}

    if search == "GridSearchCV":
        gs = GridSearchCV(model, params, cv=5, scoring="r2")
    else:
        gs = RandomizedSearchCV(model, params, n_iter=5, cv=5, scoring="r2", random_state=42)

    with st.spinner("Training..."):
        gs.fit(X_train, y_train)

    best = gs.best_estimator_
    train_pred = best.predict(X_train)
    test_pred = best.predict(X_test)

    result = pd.DataFrame({
        "Metric": ["MSE", "RMSE", "MAE", "R2 Score"],
        "Train": [
            mean_squared_error(y_train, train_pred),
            np.sqrt(mean_squared_error(y_train, train_pred)),
            mean_absolute_error(y_train, train_pred),
            r2_score(y_train, train_pred)
        ],
        "Test": [
            mean_squared_error(y_test, test_pred),
            np.sqrt(mean_squared_error(y_test, test_pred)),
            mean_absolute_error(y_test, test_pred),
            r2_score(y_test, test_pred)
        ]
    })

    st.session_state["result"] = result
    st.session_state["name"] = model_name
    st.session_state["model_bytes"] = pickle.dumps(best)

if "result" in st.session_state:
    st.subheader(st.session_state["name"])
    st.table(st.session_state["result"].set_index("Metric").round(4))
    st.download_button(
        "Download Model",
        data=st.session_state["model_bytes"],
        file_name=st.session_state["name"].replace(" ", "_") + ".pkl"
    )
else:
    st.write("Select a model in the sidebar and click Train Model.")
