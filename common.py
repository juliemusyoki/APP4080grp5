"""Shared data loading + preprocessing. Everyone imports from here."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Download from https://data.mendeley.com/datasets/8gx2fvg2k6/5
DATA_PATH = "DataCoSupplyChainDataset.csv"

# IDs / personal info / free text: no predictive value, so we drop them
JUNK_COLS = [
    "Customer Email", "Customer Password", "Customer Fname", "Customer Lname",
    "Customer Street", "Customer Zipcode", "Customer Id", "Order Customer Id",
    "Order Id", "Order Item Id", "Product Card Id", "Product Image",
    "Product Description", "Order Zipcode", "Product Status",
    "order date (DateOrders)", "shipping date (DateOrders)",
]

# Columns that would leak the answer for each target (IMPORTANT: explain this in your report)
TARGETS = {
    "fraud": dict(
        y=lambda d: (d["Order Status"] == "SUSPECTED_FRAUD").astype(int),
        drop=["Order Status"],
    ),
    "late": dict(
        y=lambda d: d["Late_delivery_risk"],
        drop=["Late_delivery_risk", "Delivery Status", "Days for shipping (real)"],
    ),
    "sales": dict(
        y=lambda d: d["Sales"],
        drop=["Sales", "Order Item Total", "Sales per customer",
              "Benefit per order", "Order Profit Per Order"],
    ),
    "quantity": dict(
        y=lambda d: d["Order Item Quantity"],
        drop=["Order Item Quantity", "Sales", "Order Item Total", "Sales per customer",
              "Benefit per order", "Order Profit Per Order"],
    ),
}


def load_raw(path=DATA_PATH):
    return pd.read_csv(path, encoding="latin-1")  # file is not UTF-8


def get_xy(target, sample=None, path=DATA_PATH, random_state=42):
    """Return X, y for 'fraud', 'late', 'sales' or 'quantity'. `sample` = max rows (for speed)."""
    df = load_raw(path)
    if sample and len(df) > sample:
        df = df.sample(sample, random_state=random_state)
    cfg = TARGETS[target]
    y = cfg["y"](df)
    X = df.drop(columns=cfg["drop"] + JUNK_COLS, errors="ignore")
    # encode text columns as integer codes, fill gaps
    for c in X.select_dtypes(include="object").columns:
        X[c] = X[c].astype("category").cat.codes
    X = X.fillna(0)
    return X, y


def split_scale(X, y, classification=True, test_size=0.2, random_state=42):
    strat = y if classification else None
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=strat)
    scaler = StandardScaler().fit(Xtr)
    return Xtr, Xte, ytr, yte, scaler.transform(Xtr), scaler.transform(Xte)
