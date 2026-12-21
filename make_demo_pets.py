"""Generate synthetic pet profiles for the Sponsor tab (no real PetFinder.my data is published).
Usage: python make_demo_pets.py  ->  pets_demo.json
"""
import json
import numpy as np

rng = np.random.default_rng(11)
NAMES = ["Mochi", "Biscuit", "Luna", "Ginger", "Pepper", "Coco", "Bruno", "Nala", "Teddy", "Mango",
         "Oreo", "Simba", "Daisy", "Rocky", "Kiko", "Maple", "Shadow", "Peanut", "Bella", "Tofu",
         "Churro", "Sage", "Boba", "Ziggy"]

pets = []
for i, name in enumerate(NAMES):
    species = int(rng.choice([1, 2], p=[0.55, 0.45]))
    age = int(np.clip(rng.lognormal(np.log(9), 0.9), 1, 144))
    pets.append({
        "id": i + 1, "name": name,
        "Type": species, "Age": age,
        "Gender": int(rng.choice([1, 2, 3], p=[0.45, 0.45, 0.10])),
        "MaturitySize": int(rng.choice([1, 2, 3, 4], p=[0.2, 0.55, 0.22, 0.03])),
        "FurLength": int(rng.choice([1, 2, 3], p=[0.55, 0.35, 0.10])),
        "Vaccinated": int(rng.choice([1, 2, 3], p=[0.45, 0.45, 0.10])),
        "Dewormed": int(rng.choice([1, 2, 3], p=[0.6, 0.32, 0.08])),
        "Sterilized": int(rng.choice([1, 2, 3], p=[0.3, 0.6, 0.10])),
        "Health": int(rng.choice([1, 2, 3], p=[0.88, 0.1, 0.02])),
        "Quantity": int(rng.choice([1, 2, 3], p=[0.8, 0.14, 0.06])),
        "Fee": int(rng.choice([0, 0, 0, 50, 100])),
        "PhotoAmt": int(rng.integers(0, 9)),
        "VideoAmt": int(rng.choice([0, 0, 0, 1])),
        "desc_len": int(np.clip(rng.lognormal(np.log(250), 0.8), 20, 1500)),
    })

with open("pets_demo.json", "w") as f:
    json.dump(pets, f, indent=1)
print(len(pets), "synthetic pets written to pets_demo.json")
