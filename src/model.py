import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from src.preprocessing import FEATURE_COLUMNS, TARGET

CATEGORICAL = ["season", "holiday", "workingday", "weather", "year", "month", "day", "hour", "dayofweek"]
NUMERIC = ["temp", "atemp", "humidity", "windspeed"]

def build_preprocessor():
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipe, NUMERIC),
        ("categorical", categorical_pipe, CATEGORICAL)
    ])

def train_and_evaluate(df: pd.DataFrame):
    data = df.sort_values("datetime").reset_index(drop=True)
    split_index = int(len(data) * 0.8)
    train = data.iloc[:split_index]
    test = data.iloc[split_index:]

    X_train, y_train = train[FEATURE_COLUMNS], train[TARGET]
    X_test, y_test = test[FEATURE_COLUMNS], test[TARGET]

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=180, max_depth=18, min_samples_leaf=2,
            random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=140, learning_rate=0.05, max_depth=3,
            loss="huber", random_state=42
        )
    }

    rows = []
    fitted = {}
    for name, estimator in models.items():
        pipe = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", estimator)
        ])
        pipe.fit(X_train, y_train)
        predictions = np.maximum(0, pipe.predict(X_test))
        rows.append({
            "Model": name,
            "MAE": mean_absolute_error(y_test, predictions),
            "RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
            "R2": r2_score(y_test, predictions)
        })
        fitted[name] = pipe

    results = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    best_name = results.iloc[0]["Model"]
    split_info = {"train_rows":len(train), "test_rows":len(test)}
    return results, best_name, fitted[best_name], split_info

def predict_one(pipeline, input_row):
    row = pd.DataFrame([input_row])
    dt = pd.to_datetime(row["datetime"])
    row["year"] = dt.dt.year
    row["month"] = dt.dt.month
    row["day"] = dt.dt.day
    row["hour"] = dt.dt.hour
    row["dayofweek"] = dt.dt.dayofweek
    prediction = float(pipeline.predict(row[FEATURE_COLUMNS])[0])
    return max(0, prediction)
