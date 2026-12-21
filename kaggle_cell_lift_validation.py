# ===== FurFund: does the ranking beat random? (run AFTER the first model cell, same notebook) =====
# Uses y and oof (out-of-fold predictions) that the first cell already created, so no leakage:
# every pet is scored by a model that never saw it during training.
import numpy as np, pandas as pd

rng = np.random.default_rng(0)
base = y.mean()
print(f"base rate of long-stay pets: {base:.3f}  (this is what random ranking achieves)\n")

def precision_at(p, frac):
    k = int(len(p) * frac)
    top = np.argsort(-p)[:k]
    return y[top].mean(), top

rows = []
for name in ["logistic (exportable)", "hist gbm"]:
    p = oof[name]
    for frac in [0.05, 0.10, 0.20]:
        prec, top = precision_at(p, frac)
        # bootstrap 95% CI on lift: resample pets, re-rank, re-measure
        lifts = []
        for _ in range(300):
            idx = rng.integers(0, len(y), len(y))
            yb, pb = y[idx], p[idx]
            k = int(len(yb) * frac)
            lifts.append(yb[np.argsort(-pb)[:k]].mean() / yb.mean())
        lo, hi = np.percentile(lifts, [2.5, 97.5])
        rows.append((name, f"top {int(frac*100)}%", round(prec, 3), round(prec / base, 2), f"{lo:.2f}-{hi:.2f}"))

print(pd.DataFrame(rows, columns=["model", "slice", "long-stay rate in slice", "lift vs random", "95% CI"]).to_string(index=False))

# Error analysis: where does the ranking fail? Look at the highest-scored pets that were actually adopted quickly.
p = oof["logistic (exportable)"]
top = np.argsort(-p)[: int(len(p) * 0.10)]
miss = ad.iloc[top][ad.iloc[top]["AdoptionSpeed"] <= 1]
print(f"\nIn the top-10% risk slice, {len(miss)} of {len(top)} pets ({len(miss)/len(top):.0%}) were adopted within 30 days.")
print("Their typical profile (medians):")
print(miss[["Age", "PhotoAmt", "Health", "Fee"]].median().round(1).to_string())
print("\nNote: AdoptionSpeed is observed on listings, not on donations. This validates the RANKING of pets by")
print("expected wait, not the amount of money raised. State this plainly in the writeup.")
