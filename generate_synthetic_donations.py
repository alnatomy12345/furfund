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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaigns", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--scale-conv", type=float, default=1.0, help="multiply human conversion rate (sensitivity)")
    ap.add_argument("--out", default="synth")
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True)
    camp = make_campaigns(a.campaigns, rng)
    sess = make_sessions(camp, rng, a.scale_conv)
    don = make_donations(camp, sess, rng, a.scale_conv)

    camp.to_csv(f"{a.out}/campaigns.csv", index=False)
    sess.to_csv(f"{a.out}/sessions.csv", index=False)
    don.to_csv(f"{a.out}/donations.csv", index=False)

    real = don[don.is_fraud == 0]
    print(f"campaigns={len(camp)} sessions={len(sess)} donations={len(don)}")
    print(f"bot sessions={sess.is_bot.mean():.1%}  fraudulent donations={don.is_fraud.mean():.1%}")
    print(f"human donations total=${real.amount_usd.sum():,.0f}  median=${real.amount_usd.median():.2f}")
    print(f"raised/goal median ratio={(real.groupby('campaign_id').amount_usd.sum() / camp.set_index('campaign_id').goal_usd).median():.2f}")
