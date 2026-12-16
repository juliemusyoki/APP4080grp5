import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, recall_score, f1_score,
                             mean_absolute_error, mean_squared_error)
from tensorflow import keras
from common import get_xy, split_scale

# Match the other parts: classification used a 5,000-row sample, regression used all rows.
# If Part A re-runs with a bigger SAMPLE, change SAMPLE_CLS to the same number.
SAMPLE_CLS = 5000
SAMPLE_REG = None
EPOCHS = 10

# Same extra column drops as regression.py, so results are comparable with Part B
REG_EXTRA_DROPS = {
    "sales": ["Order Item Product Price", "Product Price",
              "Order Item Quantity", "Order Item Profit Ratio"],
    "quantity": ["Sales", "Order Item Total", "Sales per customer", "Benefit per order",
                 "Order Profit Per Order", "Order Item Product Price", "Product Price",
                 "Order Item Profit Ratio"],
}


def build(n_features, classification):
    keras.utils.set_random_seed(42)
    model = keras.Sequential([
        keras.layers.Input(shape=(1, n_features)),   # 1 timestep, all features
        keras.layers.SimpleRNN(64, activation="relu"),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dense(1, activation="sigmoid" if classification else "linear"),
    ])
    model.compile(optimizer="adam",
                  loss="binary_crossentropy" if classification else "mse")
    return model


def run(target, classification):
    X, y = get_xy(target, sample=SAMPLE_CLS if classification else SAMPLE_REG)
    if not classification:
        X = X.drop(columns=REG_EXTRA_DROPS[target], errors="ignore")
    _, _, ytr, yte, Xtr_s, Xte_s = split_scale(X, y, classification=classification)
    Xtr_s = Xtr_s.reshape((Xtr_s.shape[0], 1, Xtr_s.shape[1]))
    Xte_s = Xte_s.reshape((Xte_s.shape[0], 1, Xte_s.shape[1]))

    model = build(Xtr_s.shape[2], classification)
    model.fit(Xtr_s, ytr, epochs=EPOCHS, batch_size=256, validation_split=0.2, verbose=2)
    pred = model.predict(Xte_s).ravel()

    if classification:
        p = (pred > 0.5).astype(int)
        row = {"Task": target, "Model": "RNN",
               "Accuracy": round(accuracy_score(yte, p), 4),
               "Recall": round(recall_score(yte, p, zero_division=0), 4),
               "F1": round(f1_score(yte, p, zero_division=0), 4)}
    else:
        row = {"Task": target, "Model": "RNN",
               "MAE": round(mean_absolute_error(yte, pred), 4),
               "RMSE": round(float(np.sqrt(mean_squared_error(yte, pred))), 4)}
    print(row)
    return row


if __name__ == "__main__":
    cls = [run("fraud", True), run("late", True)]
    reg = [run("sales", False), run("quantity", False)]
    pd.DataFrame(cls + reg).to_csv("rnn_results.csv", index=False)
    print("\nClassification:\n", pd.DataFrame(cls).to_string(index=False))
    print("\nRegression:\n", pd.DataFrame(reg).to_string(index=False))
    print("\nSaved rnn_results.csv")