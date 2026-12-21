# ===== FurFund: bot classifier (one paste, one cell; needs NO competition data) =====
# Part 1 is the simulator from generate_synthetic_donations.py, included so you do not need to upload anything.
# Part 2 trains a bot classifier on simulated visits and tests it honestly, including a harder "stealth bot" test.
"""
Synthetic donation + bot-traffic generator for FurFund.

IMPORTANT: every rate below is an ASSUMPTION chosen for plausibility, not a
measured value. State this in the writeup and run sensitivity checks
(--scale-conv) rather than presenting results as real-world forecasts.

Outputs (CSV, written to --out):
  campaigns.csv  one row per fundraising campaign
  sessions.csv   one row per visitor session (human or bot) with behaviour features
  donations.csv  one row per simulated (sandbox) donation

Usage:
  python generate_synthetic_donations.py --campaigns 2000 --seed 7 --out synth
"""
import argparse, os
import numpy as np
import pandas as pd

# ---- Assumptions (edit and document) ----
HUMAN_CONV_BASE = 0.020      # P(donate) for an average human session
BOT_FRACTION = 0.18          # share of sessions that are bots
BOT_FAKE_DONATION_RATE = 0.04  # bots attempting card-testing / fake donations
MEAN_LOG_DONATION = np.log(8.0)  # median human donation ~ USD 8
SD_LOG_DONATION = 0.65
CAMPAIGN_DAYS = 21


def make_campaigns(n, rng):
    species = rng.choice(["dog", "cat"], n, p=[0.55, 0.45])
    age_m = np.clip(rng.lognormal(np.log(10), 0.9, n), 1, 180).round()
    vaccinated = rng.choice([1, 2, 3], n, p=[0.45, 0.45, 0.10])   # yes / no / unsure
    sterilized = rng.choice([1, 2, 3], n, p=[0.35, 0.55, 0.10])
    health = rng.choice([1, 2, 3], n, p=[0.85, 0.12, 0.03])       # healthy / minor / serious
    has_photo = rng.integers(1, 8, n)
    story_len = np.clip(rng.lognormal(np.log(350), 0.6, n), 40, 2000).round()
    medical_need = (health >= 2).astype(int)
    # goal driven by need; log-normal noise
    goal = np.exp(np.log(120) + 0.9 * medical_need + 0.25 * (vaccinated == 2) + rng.normal(0, 0.4, n)).round(-1)
    # latent appeal: story length and photos help a bit, serious health helps urgency
    appeal = (0.25 * np.log(story_len / 350) + 0.05 * (has_photo - 4)
              + 0.20 * medical_need + rng.normal(0, 0.35, n))
    return pd.DataFrame({
        "campaign_id": np.arange(n), "species": species, "age_months": age_m,
        "vaccinated": vaccinated, "sterilized": sterilized, "health": health,
        "photo_count": has_photo, "story_len": story_len, "goal_usd": goal,
        "appeal": appeal,
    })


def make_sessions(camp, rng, conv_scale=1.0):
    rows = []
    for c in camp.itertuples():
        # traffic depends on appeal; heavy tailed
        n_sessions = int(np.clip(rng.lognormal(np.log(60) + 0.8 * c.appeal, 0.9), 5, 4000))
        is_bot = rng.random(n_sessions) < BOT_FRACTION
        for b in is_bot:
            if b:
                rows.append((c.campaign_id, 1,
                             rng.exponential(1.5),                 # seconds on page (fast)
                             rng.poisson(0.3),                     # mouse events
                             rng.choice([0, 1], p=[0.4, 0.6]),     # honeypot filled
                             rng.poisson(6),                       # requests/min from same IP
                             rng.integers(0, 3)))                  # distinct amounts tried
            else:
                rows.append((c.campaign_id, 0,
                             rng.lognormal(np.log(35), 0.8),
                             rng.poisson(25),
                             0 if rng.random() > 0.002 else 1,
                             rng.poisson(0.4),
                             rng.integers(0, 2)))
    cols = ["campaign_id", "is_bot", "seconds_on_page", "mouse_events",
            "honeypot_filled", "reqs_per_min_ip", "amounts_tried"]
    s = pd.DataFrame(rows, columns=cols)
    s["session_id"] = np.arange(len(s))
    return s


def make_donations(camp, sess, rng, conv_scale=1.0):
    appeal = camp.set_index("campaign_id")["appeal"]
    p_h = HUMAN_CONV_BASE * conv_scale * np.exp(1.2 * sess["campaign_id"].map(appeal))
    p_h = np.clip(p_h, 0, 0.5)
    human_don = (sess["is_bot"] == 0) & (rng.random(len(sess)) < p_h)
    bot_don = (sess["is_bot"] == 1) & (rng.random(len(sess)) < BOT_FAKE_DONATION_RATE)
    d = sess[human_don | bot_don].copy()
    d["is_fraud"] = d["is_bot"]
    amt = np.where(d["is_bot"] == 1,
                   rng.choice([1, 1, 2, 5], len(d)),                       # card testing: small amounts
                   np.exp(rng.normal(MEAN_LOG_DONATION, SD_LOG_DONATION, len(d))).round(2))
    d["amount_usd"] = amt
    d["day"] = rng.integers(0, CAMPAIGN_DAYS, len(d))
    return d[["session_id", "campaign_id", "amount_usd", "day", "is_fraud"]].reset_index(drop=True)




# ===================== Part 2: classifier (variables are prefixed so they never overwrite the adoption cells) =====================
import json
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

rng = np.random.default_rng(7)
camp = make_campaigns(1000, rng)
sess = make_sessions(camp, rng)
don = make_donations(camp, sess, rng)
FEATS = ["seconds_on_page", "mouse_events", "honeypot_filled", "reqs_per_min_ip", "amounts_tried"]
Xb = sess[FEATS].astype(float).values
yb = sess["is_bot"].values
groups = sess["campaign_id"].values
print(f"sessions={len(sess)}  bot share={yb.mean():.1%}  (simulated, so every number below is about the simulator, not the real world)")

# Harder test set: 30% of bots behave like humans (slow, move the mouse, no honeypot, low request rate).
rs = np.random.default_rng(99)
Xb_stealth = Xb.copy()
stealth = (yb == 1) & (rs.random(len(yb)) < 0.30)
Xb_stealth[stealth, 0] = rs.lognormal(np.log(35), 0.8, stealth.sum())
Xb_stealth[stealth, 1] = rs.poisson(20, stealth.sum())
Xb_stealth[stealth, 2] = 0
Xb_stealth[stealth, 3] = rs.poisson(0.6, stealth.sum())
print(f"stealth bots in the hard test: {stealth.sum()} of {int(yb.sum())} bots")

def site_rules_score(M):
    # the hand-written rules currently on the website
    s = (M[:, 0] < 4) * 2 + (M[:, 1] < 3) * 1 + (M[:, 2] > 0) * 4 + (M[:, 3] >= 3) * 3 + (M[:, 4] > 6) * 1
    return s.astype(float)

bot_models = {
    "logistic (exportable)": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    "hist gbm": lambda: HistGradientBoostingClassifier(max_depth=4, learning_rate=0.08, max_iter=150, random_state=42),
}
oof_bot = {k: np.zeros(len(yb)) for k in bot_models}
oof_bot_stealth = {k: np.zeros(len(yb)) for k in bot_models}
for tr, te in GroupKFold(5).split(Xb, yb, groups):      # split by campaign: no campaign appears in train and test
    for k, mk in bot_models.items():
        m = mk().fit(Xb[tr], yb[tr])
        oof_bot[k][te] = m.predict_proba(Xb[te])[:, 1]
        oof_bot_stealth[k][te] = m.predict_proba(Xb_stealth[te])[:, 1]
rules, rules_s = site_rules_score(Xb), site_rules_score(Xb_stealth)

def recall_at_fpr(score, yv, fpr=0.01):
    thr = np.quantile(score[yv == 0], 1 - fpr)      # block at most 1% of real people
    return (score[yv == 1] > thr).mean(), thr

rows = []
for name, s, ss in [("site rules (hand-written)", rules, rules_s)] + [(k, oof_bot[k], oof_bot_stealth[k]) for k in bot_models]:
    r1, _ = recall_at_fpr(s, yb)
    r2, _ = recall_at_fpr(ss, yb)
    rows.append((name, round(roc_auc_score(yb, s), 4), round(r1, 3), round(r2, 3)))
print()
print(pd.DataFrame(rows, columns=["model", "AUC (normal bots)", "bots caught @1% humans blocked", "same, with 30% stealth bots"]).to_string(index=False))

# Money view at the exportable model's 1%-FPR threshold
p = oof_bot["logistic (exportable)"]
_, thr = recall_at_fpr(p, yb)
blocked = p > thr
d = don.assign(blocked=blocked[don.session_id.values])
human, fraud = d[d.is_fraud == 0], d[d.is_fraud == 1]
print(f"\nat the 1% threshold: human donation dollars wrongly blocked = {human[human.blocked].amount_usd.sum() / human.amount_usd.sum():.1%}, "
      f"fraud attempts stopped = {fraud.blocked.mean():.1%}")

# Which signal matters? (honest check on what the model leans on)
lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(Xb, yb)
print("\nstandardised coefficients (bigger magnitude = more influence):")
print(pd.Series(lr[-1].coef_[0], index=FEATS).sort_values().round(2).to_string())

# Export for the website
sc, clf = lr[0], lr[-1]
_, thr_all = recall_at_fpr(lr.predict_proba(Xb)[:, 1], yb)
export = {"features": FEATS, "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(), "coef": clf.coef_[0].tolist(),
          "intercept": float(clf.intercept_[0]), "block_threshold": float(thr_all),
          "note": "trained on SIMULATED sessions only; thresholds must be recalibrated on real traffic"}
json.dump(export, open("/kaggle/working/bot_model.json", "w"), indent=1)
print("\nsaved /kaggle/working/bot_model.json")
