# FurFund: cost per 1,000 active users vs funds raised

All fundraising numbers below come from the synthetic simulator (`generate_synthetic_donations.py`). They are
assumptions to test the economics, **not measurements**. Replace them with real figures if a pilot runs.

Definition used here: 1,000 active users = 1,000 sessions per month (some are bots, see below).

## 1. What it costs to run

| Item | Per month | How |
|---|---|---|
| Hosting (static site) | $0 | Free static hosting (e.g. Cloudflare Pages or GitHub Pages) |
| Model inference | $0 | Gradient-boosting model runs in the visitor's browser; no server, no API |
| Bandwidth, 1,000 first-time visits | under $0.01 even at paid rates | About 46 KB per visit when compressed (measured), roughly 46 MB total; at an assumed $0.09 per GB that is about $0.004 |
| Domain name (optional) | about $1 | About $12 a year, a flat cost not tied to users |
| Database / backend | $0 | None in the demo; payments are simulated |

Measured page weight (first visit): 161 KB uncompressed, 46 KB compressed. Most of it is the model file (`model_gbm.json`, 37.5 KB compressed).

## 2. What it might raise (simulated)

Human donations per 1,000 sessions, averaged over three simulation seeds, at three conversion assumptions:

| Human conversion vs baseline | Funds per 1,000 sessions | Share of attempted donations that are bot fraud |
|---|---|---|
| 1.0x (baseline 2%) | about $219 (range $212-231) | 23% |
| 0.5x | about $113 (range $101-127) | 38% |
| 0.25x | about $57 (range $51-63) | 55% |

Even at a quarter of the baseline conversion, hosting and inference cost (about $0) is far below the funds raised, so the
margin does not depend on the conversion assumption.

## 3. Costs that do exist once real money moves

- **Payment processing fees.** These are not hosting costs and are paid per donation. They are typically a percentage plus a fixed fee per transaction (provider and country dependent, so check the chosen provider). On a typical $8 donation this can be several percent of the gift, and it is the largest real cost.
- **Fraud losses and chargebacks.** In the simulation bots stay constant while human conversion varies, so the fraud share rises as conversion falls (23% to 55% above). This is why the bot filter matters. The simulated bot rates are my assumptions.

## 4. Limits of this estimate

- Conversion rates, donation sizes and bot rates are simulated assumptions; no real donation data was used.
- Page views come from the Pawpularity dataset only as a concept; nothing here validates money raised.
- Bandwidth figure assumes every visit loads the files fresh; browser caching would lower it.
