# ===== FurFund: export a gradient-boosting model that runs in the browser =====
# Run AFTER the first model cell in the same notebook (needs X, y, skf, roc_auc_score from it).
# Uses plain sklearn GradientBoostingClassifier with small trees, exported as JSON arrays,
# so the website needs no ML library and costs nothing to run.
import json, numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score

gb = GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                                subsample=0.8, random_state=42)
oof_gb = cross_val_predict(gb, X, y, cv=skf, method="predict_proba")[:, 1]
auc = roc_auc_score(y, oof_gb)
k = int(len(y) * 0.10)
lift10 = y[np.argsort(-oof_gb)[:k]].mean() / y.mean()
print(f"exportable GBM  CV AUC={auc:.3f}  lift@top10%={lift10:.2f}x   (logistic was 0.679 / 1.64x)")

gb.fit(X, y)

def export_gbm(model, feature_names):
    prior = float(model.init_.class_prior_[1]) if hasattr(model.init_, "class_prior_") else float(y.mean())
    trees = []
    for est in model.estimators_[:, 0]:
        t = est.tree_
        trees.append({
            "left": t.children_left.tolist(), "right": t.children_right.tolist(),
            "feature": t.feature.tolist(), "threshold": [float(v) for v in t.threshold],
            "value": [float(v) for v in t.value[:, 0, 0]],
        })
    return {"init_raw": float(np.log(prior / (1 - prior))), "learning_rate": float(model.learning_rate),
            "features": list(feature_names), "trees": trees, "cv_auc": float(auc), "lift_top10": float(lift10)}

out = export_gbm(gb, X.columns)
# sanity check: exported math must match sklearn exactly
def predict_json(m, row):
    raw = m["init_raw"]
    for t in m["trees"]:
        n = 0
        while t["left"][n] != -1:
            n = t["left"][n] if row[t["feature"][n]] <= t["threshold"][n] else t["right"][n]
        raw += m["learning_rate"] * t["value"][n]
    return 1 / (1 + np.exp(-raw))

sample = X.iloc[:200]
mine = np.array([predict_json(out, r.values) for _, r in sample.iterrows()])
ref = gb.predict_proba(sample)[:, 1]
print("max difference vs sklearn on 200 pets:", float(np.abs(mine - ref).max()))

with open("/kaggle/working/model_gbm.json", "w") as f:
    json.dump(out, f)
import os
print("saved /kaggle/working/model_gbm.json  size KB:", round(os.path.getsize("/kaggle/working/model_gbm.json") / 1024))
