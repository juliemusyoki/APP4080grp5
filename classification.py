import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, recall_score, f1_score
from xgboost import XGBClassifier
from common import get_xy, split_scale

MODELS = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "LDA": LinearDiscriminantAnalysis(),
    "Gaussian NB": GaussianNB(),
    "SVM": SVC(),                      
    "kNN": KNeighborsClassifier(),
    "Random Forest": RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42),
    "Extra Trees": ExtraTreesClassifier(n_estimators=100, n_jobs=-1, random_state=42),
    "XGBoost": XGBClassifier(eval_metric="logloss", n_jobs=-1),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
}

SAMPLE = 5000   


def run(target):
    X, y = get_xy(target, sample=SAMPLE)
    Xtr, Xte, ytr, yte, Xtr_s, Xte_s = split_scale(X, y, classification=True)
    rows = []
    for name, model in MODELS.items():
        model.fit(Xtr_s, ytr)
        pred = model.predict(Xte_s)
        rows.append({"Model": name,
                     "Accuracy": accuracy_score(yte, pred),
                     "Recall": recall_score(yte, pred),
                     "F1": f1_score(yte, pred)})
        print(rows[-1])
    res = pd.DataFrame(rows).sort_values("F1", ascending=False).round(4)
    res.to_csv(f"classification_{target}_results.csv", index=False)
    print(f"\n=== {target} ===\n", res.to_string(index=False))


if __name__ == "__main__":
    run("fraud")   
    run("late")