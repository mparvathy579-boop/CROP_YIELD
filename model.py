import os

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


df = pd.read_csv("crop-yield.csv")

target = "Crop_Yield_ton_per_hectare"
crops = ["Rice", "Potato", "Wheat", "Cotton", "Maize", "Sugarcane"]

df["Season"] = df["Season"].replace(
    {
        "Rabi": "Winter",
        "Kharif": "Monsoon",
        "Zaid": "Summer",
    }
)

os.makedirs("models", exist_ok=True)

for crop in crops:
    crop_data = df[df["Crop_Type"] == crop].copy()
    if crop_data.empty:
        raise ValueError(f"No data found for crop: {crop}")

    X = crop_data.drop(columns=[target, "Crop_Type"])
    y = crop_data[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    numerical_cols = X.select_dtypes(include=["number"]).columns
    categorical_cols = X.select_dtypes(exclude=["number"]).columns

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), numerical_cols),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_cols,
            ),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=300,
                    min_samples_leaf=2,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print(f"\n{crop.upper()} MODEL")
    print("MAE:", mean_absolute_error(y_test, y_pred))
    print("MSE:", mean_squared_error(y_test, y_pred))
    print("R2 Score:", r2_score(y_test, y_pred))

    model_path = os.path.join("models", f"{crop.lower()}_model.pkl")
    joblib.dump(model, model_path)
    print("Saved model to:", model_path)
