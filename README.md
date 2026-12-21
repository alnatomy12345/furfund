# FurFund

Entry for the Kaggle hackathon "PetFinder.my - AI Fur Good".

FurFund is a static, near-zero-cost fundraising tool for rescuers and shelters. A gradient-boosting model
(trained on the PetFinder.my Adoption Prediction starter data) ranks pets by their risk of waiting 100+ days
for adoption, so supporters can sponsor the pets who need help most. Checkout is simulated (sandbox).

**Live demo:** https://alnatomy12345.github.io/furfund/

## What is real and what is simulated
- Real data: the model is trained on PetFinder.my's historical Adoption Prediction dataset on Kaggle.
- Simulated: all donations, visitors and bot traffic come from `generate_synthetic_donations.py`; the pets shown
  in the demo are synthetic (`make_demo_pets.py`). No money moves. No live PetFinder.my site was queried.
- Validation covers the ranking of pets by expected wait, not money raised.

## Files
| File | Purpose |
|---|---|
| `index.html` | The whole site (runs the model in the browser) |
| `model.json`, `model_gbm.json` | Exported model weights (logistic and gradient boosting) |
| `pets_demo.json` | Synthetic demo pets |
| `kaggle_cell_adoption_model.py` | Notebook cell: baselines, cross-validation, logistic export |
| `kaggle_cell_lift_validation.py` | Notebook cell: ranking vs random, error analysis |
| `kaggle_cell_export_gbm.py` | Notebook cell: exports the browser-ready gradient-boosting model |
| `kaggle_cell_bot_classifier.py` | Notebook cell: bot classifier on simulated traffic, with stealth-bot stress test |
| `generate_synthetic_donations.py`, `make_demo_pets.py` | Synthetic data generators |
| `cost_estimate.md` | Hosting and inference cost per 1,000 users |

## Run locally
Put the files in one folder, run `python -m http.server 8000`, open `http://localhost:8000`.

License: MIT.
