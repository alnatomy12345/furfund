# ===== FurFund: long-stay risk model (paste into ONE Kaggle cell and run) =====
# Target: AdoptionSpeed == 4 ("not adopted after 100 days") = long-stay pet.
# Compares: majority baseline, logistic regression (browser-exportable), gradient boosting.
# Exports: /kaggle/working/model.json for the static site.
import json, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.dummy import DummyClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

base = "/kaggle/input/competitions/petfinder-ai-fur-good/petfinder-adoption-prediction"
ad = pd.read_csv(f"{base}/train/train.csv")

# --- features: every one is something a rescuer can type into a form ---
FEATURES = [  # (column, transform)
    ("Type", "id"), ("Age", "log1p"), ("Gender", "id"), ("MaturitySize", "id"),
    ("FurLength", "id"), ("Vaccinated", "id"), ("Dewormed", "id"), ("Sterilized", "id"),
    ("Health", "id"), ("Quantity", "id"), ("Fee", "log1p"), ("PhotoAmt", "id"),
    ("VideoAmt", "id"), ("desc_len", "log1p"),
]
ad["desc_len"] = ad["Description"].fillna("").str.len()
X = pd.DataFrame({c: (np.log1p(ad[c]) if t == "log1p" else ad[c]).astype(float) for c, t in FEATURES})
y = (ad["AdoptionSpeed"] == 4).astype(int).values
print("positive rate (long-stay):", round(y.mean(), 3))

skf = StratifiedKFold(5, shuffle=True, random_state=42)
models = {
    "majority baseline": DummyClassifier(strategy="prior"),
    "logistic (exportable)": make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000)),
    "hist gbm": HistGradientBoostingClassifier(max_depth=5, learning_rate=0.06, max_iter=250, random_state=42),
}
oof = {}
for name, m in models.items():
    p = cross_val_predict(m, X, y, cv=skf, method="predict_proba")[:, 1]
    oof[name] = p
    print(f"{name:22s} AUC={roc_auc_score(y, p):.3f}  AP={average_precision_score(y, p):.3f}  Brier={brier_score_loss(y, p):.3f}")

# --- honest error analysis: how good is the top-risk decile? ---
p = oof["logistic (exportable)"]
dec = pd.qcut(p, 10, labels=False, duplicates="drop")
tab = pd.DataFrame({"decile": dec, "y": y}).groupby("decile").y.agg(["mean", "size"])
print("\nlong-stay rate by predicted-risk decile (0=lowest):")
print(tab.round(3))

# --- fit final logistic on all data and export for the browser ---
sc = StandardScaler().fit(X)
lr = LogisticRegression(C=0.5, max_iter=2000).fit(sc.transform(X), y)
export = {
    "target": "P(long-stay: not adopted after 100 days)",
    "features": [{"name": c, "transform": t} for c, t in FEATURES],
    "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
    "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0]),
    "cv_auc": float(roc_auc_score(y, oof["logistic (exportable)"])),
    "base_rate": float(y.mean()),
}
with open("/kaggle/working/model.json", "w") as f:
    json.dump(export, f, indent=1)
print("\nsaved /kaggle/working/model.json")
print("coefficients (standardized):")
print(pd.Series(lr.coef_[0], index=[c for c, _ in FEATURES]).sort_values().round(3))
