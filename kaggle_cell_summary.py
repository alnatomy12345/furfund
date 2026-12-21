# ===== FurFund: summary of key numbers (add as the LAST cell, after the other four have run) =====
import numpy as np
print("=== NUMBERS FOR THE WRITEUP ===")
print(f"pets: {len(y)}  long-stay rate: {y.mean():.3f}")
print(f"deployed model (exported GBM): CV AUC={auc:.3f}  lift@top10%={lift10:.2f}x")
for name, p in [("logistic (exportable)", oof["logistic (exportable)"]), ("hist gbm (comparison)", oof["hist gbm"]), ("deployed GBM", oof_gb)]:
    out = []
    for frac in (0.05, 0.10, 0.20):
        k = int(len(p) * frac)
        rate = y[np.argsort(-p)[:k]].mean()
        out.append(f"top {int(frac*100)}%: rate {rate:.3f}, lift {rate / y.mean():.2f}x")
    print(f"{name:24s}", " | ".join(out))
