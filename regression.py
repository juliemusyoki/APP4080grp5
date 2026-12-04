
"""Train and compare seven regression models on the DataCo dataset."""

import pandas as pd
from sklearn.linear_model import Lasso, Ridge, LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

from common import get_xy, split_scale


def create_models():
    return [
        ("Lasso", Lasso(alpha=0.1, max_iter=10000)),
        ("Ridge", Ridge(alpha=1.0)),
        ("Light Gradient Boosting", LGBMRegressor(random_state=42, verbosity=-1)),
        ("Random Forest", RandomForestRegressor(
            n_estimators=100, max_depth=10, random_state=40, n_jobs=-1
        )),
        ("Extreme Gradient Boosting", XGBRegressor(
            random_state=42, n_jobs=-1, objective="reg:squarederror"
        )),
        ("Decision Tree", DecisionTreeRegressor(random_state=42)),
        ("Linear Regression", LinearRegression())
    ]


def evaluate_models(target):
    print("\nPreparing data for:", target)

    X, y = get_xy(target)

    if target == "sales":
        X = X.drop(
            columns=[
                "Order Item Product Price",
                "Product Price",
                "Order Item Quantity",
                "Order Item Profit Ratio"
            ],
            errors="ignore"
        )

    if target == "quantity":
        X = X.drop(
            columns=[
                "Sales",
                "Order Item Total",
                "Sales per customer",
                "Benefit per order",
                "Order Profit Per Order",
                "Order Item Product Price",
                "Product Price",
                "Order Item Profit Ratio"
            ],
            errors="ignore"
        )

    X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled = split_scale(
        X, y, classification=False
    )

    results = []

    for name, model in create_models():
        print("\nTraining:", name)

        model.fit(X_train_scaled, y_train)
        predictions = model.predict(X_test_scaled)

        mae = mean_absolute_error(y_test, predictions)
        rmse = mean_squared_error(y_test, predictions) ** 0.5

        results.append({
            "Regression Model": name,
            "MAE": mae,
            "RMSE": rmse
        })

        print("MAE:", round(mae, 4))
        print("RMSE:", round(rmse, 4))

    results_df = pd.DataFrame(results).sort_values(by="MAE")

    filename = f"regression_{target}_results.csv"
    results_df.to_csv(filename, index=False)

    print("\nResults for", target)
    print(results_df.to_string(index=False))
    print("\nSaved:", filename)

    return results_df


if __name__ == "__main__":
    sales_results = evaluate_models("sales")
    quantity_results = evaluate_models("quantity")

    sales_results.insert(0, "Prediction Target", "Sales")
    quantity_results.insert(0, "Prediction Target", "Order Item Quantity")

    combined_results = pd.concat(
        [sales_results, quantity_results],
        ignore_index=True
    )

    combined_results.to_csv("regression_results.csv", index=False)

    print("\nFINAL REGRESSION COMPARISON")
    print(combined_results.to_string(index=False))
    print("\nAll regression experiments completed successfully.")
