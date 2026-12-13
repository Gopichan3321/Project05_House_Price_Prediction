"""
generate_data.py
Synthetic residential property listings for 4 Indian cities (Hyderabad, Bengaluru,
Pune, Chennai), 2023-2024. 12,000+ listings, price in INR lakhs.

Why synthetic: Kaggle downloads were not reachable from the build environment.
The structure follows popular Kaggle housing datasets (e.g. "House Prices -
Advanced Regression", "Housing Prices in Metropolitan Areas of India"), with a
realistic NON-LINEAR price process so tree models have a real edge over linear ones:
  * price per sqft depends on city x locality tier, distance to IT hub / metro
  * diminishing returns on size, premium for villas, age depreciation,
    amenity bundles, floor premium in high-rises, builder grade
Locality names are real neighbourhoods but prices are simulated.

The raw file contains realistic listing-portal problems: area typed as text with
units, BHK written as "3 BHK", missing values, duplicate listings, a few prices
entered in rupees instead of lakhs, and impossible values.

Run:  python src/generate_data.py   -> data/raw/house_listings_raw.csv
"""
import numpy as np
import pandas as pd
from pathlib import Path

rng = np.random.default_rng(7)
N = 12_400
OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "house_listings_raw.csv"

# city: base price/sqft (INR), localities: (name, tier, km to IT hub, km to metro)
CITIES = {
    "Hyderabad": (6200, [("Gachibowli", "Prime", 2, 3), ("Kondapur", "Prime", 4, 2), ("Madhapur", "Prime", 1, 1),
                         ("Kukatpally", "Mid", 9, 1), ("Miyapur", "Mid", 12, 1), ("Manikonda", "Mid", 6, 7),
                         ("Kompally", "Outer", 22, 8), ("LB Nagar", "Outer", 28, 1), ("Shamshabad", "Outer", 25, 15)]),
    "Bengaluru": (7400, [("Whitefield", "Prime", 2, 2), ("Koramangala", "Prime", 6, 3), ("Indiranagar", "Prime", 8, 1),
                         ("HSR Layout", "Mid", 7, 4), ("Electronic City", "Mid", 1, 9), ("Hebbal", "Mid", 12, 6),
                         ("Sarjapur Road", "Outer", 10, 12), ("Yelahanka", "Outer", 20, 10), ("Hoskote", "Outer", 18, 18)]),
    "Pune":      (6800, [("Hinjewadi", "Prime", 1, 4), ("Baner", "Prime", 5, 3), ("Koregaon Park", "Prime", 12, 2),
                         ("Wakad", "Mid", 4, 6), ("Kharadi", "Mid", 2, 8), ("Hadapsar", "Mid", 9, 7),
                         ("Undri", "Outer", 18, 14), ("Talegaon", "Outer", 25, 25), ("Wagholi", "Outer", 10, 12)]),
    "Chennai":   (5900, [("OMR Thoraipakkam", "Prime", 2, 9), ("Anna Nagar", "Prime", 14, 1), ("Adyar", "Prime", 9, 3),
                         ("Velachery", "Mid", 6, 2), ("Porur", "Mid", 10, 4), ("Pallikaranai", "Mid", 5, 6),
                         ("Tambaram", "Outer", 18, 3), ("Guduvanchery", "Outer", 25, 20), ("Avadi", "Outer", 30, 12)]),
}
TIER_MULT = {"Prime": 1.55, "Mid": 1.0, "Outer": 0.68}

city = rng.choice(list(CITIES), N, p=[0.30, 0.30, 0.22, 0.18])
loc_idx = rng.integers(0, 9, N)
loc = [CITIES[c][1][i] for c, i in zip(city, loc_idx)]
locality = np.array([l[0] for l in loc]); tier = np.array([l[1] for l in loc])
it_km = np.array([l[2] for l in loc]) * rng.uniform(0.7, 1.3, N)
metro_km = np.array([l[3] for l in loc]) * rng.uniform(0.6, 1.4, N)

ptype = rng.choice(["Apartment", "Independent House", "Villa"], N, p=[0.74, 0.17, 0.09])
bhk = np.where(ptype == "Villa", rng.choice([3, 4, 5], N, p=[.35, .45, .2]),
      np.where(ptype == "Independent House", rng.choice([1, 2, 3, 4], N, p=[.1, .35, .4, .15]),
               rng.choice([1, 2, 3, 4], N, p=[.12, .43, .38, .07])))
area = np.round(bhk * rng.normal(520, 70, N) + np.where(ptype == "Villa", rng.normal(900, 250, N), 0) + rng.normal(0, 80, N), -1)
area = np.clip(area, 350, 6000)
bath = np.clip(bhk + rng.choice([-1, 0, 1], N, p=[.2, .6, .2]), 1, 6)
total_floors = np.where(ptype == "Apartment", rng.choice([4, 5, 8, 12, 14, 20, 25, 32], N, p=[.12, .16, .14, .15, .13, .14, .1, .06]),
                        rng.choice([1, 2, 3], N, p=[.25, .55, .2]))
floor = np.array([rng.integers(0, t + 1) for t in total_floors])
age = np.clip(np.round(rng.exponential(6, N)), 0, 35).astype(int)
ready = np.where(age > 0, "Ready to Move", rng.choice(["Ready to Move", "Under Construction"], N, p=[.35, .65]))
furnishing = rng.choice(["Unfurnished", "Semi-Furnished", "Furnished"], N, p=[.42, .43, .15])
builder = rng.choice(["Local", "Regional", "Premium"], N, p=[.45, .38, .17])
amen = {a: (rng.random(N) < p) for a, p in [("gym", .45), ("swimming_pool", .35), ("clubhouse", .4), ("power_backup", .7), ("gated_security", .65)]}
amen["gym"] |= builder == "Premium"; amen["swimming_pool"] |= (builder == "Premium") & (rng.random(N) < .7)
parking = np.clip(rng.poisson(np.where(bhk >= 3, 1.4, 0.8)), 0, 3)
facing = rng.choice(["East", "North", "West", "South", "North-East"], N, p=[.3, .25, .15, .1, .2])

# ---------- price process (log scale, non-linear) ----------
base = np.array([CITIES[c][0] for c in city]) * np.array([TIER_MULT[t] for t in tier])
lp = np.log(base)
lp += -0.018 * np.minimum(it_km, 25) + 0.004 * np.maximum(it_km - 25, 0)       # distance to IT hub (flattening)
lp += -0.10 * np.log1p(metro_km) + 0.05 * (metro_km < 1.5)                      # metro proximity premium
lp += np.where(ptype == "Villa", 0.22, np.where(ptype == "Independent House", 0.06, 0))
lp += -0.012 * age + 0.00025 * age ** 2                                         # depreciation flattens
lp += -0.05 * (ready == "Under Construction")
lp += np.select([builder == "Local", builder == "Premium"], [-0.06, 0.14], 0)
lp += np.select([furnishing == "Furnished", furnishing == "Semi-Furnished"], [0.07, 0.025], 0)
lp += 0.03 * amen["gym"] + 0.05 * amen["swimming_pool"] + 0.02 * amen["clubhouse"] + 0.015 * amen["power_backup"] + 0.035 * amen["gated_security"]
rel_floor = np.where(total_floors > 1, floor / total_floors, 0)
lp += np.where(total_floors >= 12, 0.08 * rel_floor, 0.0) - 0.03 * (floor == 0) * (ptype == "Apartment")
lp += 0.02 * (facing == "East") + 0.025 * (facing == "North-East")
lp += np.where((tier == "Prime") & (builder == "Premium"), 0.06, 0)            # interaction
# --- interactions a linear model can't see without hand-crafted terms ---
lp += np.where(tier == "Prime", -0.18 * np.log(area / 1000), 0.04 * np.log(area / 1000))  # size premium differs by tier
lp += np.where(city == "Bengaluru", -0.015 * np.minimum(it_km, 25), 0)                   # IT-hub pull strongest in Bengaluru
lp += np.where((ptype == "Villa") & (tier == "Outer"), 0.16, 0)                          # gated villa communities on outskirts
lp += np.where(builder == "Premium", 0.012, np.where(builder == "Local", -0.008, 0)) * age   # premium builds age better
lp += np.where(metro_km < 1.0, 0.08, np.where(metro_km < 3.0, 0.03, 0))                    # walkable-metro step
lp += np.where((ready == "Under Construction") & (tier == "Outer"), -0.10, 0)              # delivery risk on outskirts
lp += rng.normal(0, 0.09, N)
price_per_sqft = np.exp(lp)
# total price: mild diminishing returns on size + parking
price = price_per_sqft * area ** 0.97 * 1.0 + parking * rng.uniform(1.5e5, 3.5e5, N)
price_lakh = np.round(price / 1e5, 2)

df = pd.DataFrame({
    "listing_id": [f"L{i:06d}" for i in range(1, N + 1)],
    "listed_on": (pd.Timestamp("2023-01-01") + pd.to_timedelta(rng.integers(0, 730, N), "D")).strftime("%Y-%m-%d"),
    "city": city, "locality": locality, "locality_tier": tier, "property_type": ptype,
    "bhk": bhk, "area_sqft": area, "bathrooms": bath, "floor": floor, "total_floors": total_floors,
    "age_years": age, "status": ready, "furnishing": furnishing, "builder_grade": builder,
    "parking_slots": parking, "facing": facing,
    **{a: v.astype(int) for a, v in amen.items()},
    "dist_it_hub_km": it_km.round(1), "dist_metro_km": metro_km.round(1),
    "price_lakh": price_lakh,
})

# ---------- listing-portal messiness ----------
df["bhk"] = df.bhk.astype(str) + np.where(rng.random(N) < .5, " BHK", "")                      # "3 BHK" vs "3"
a = df.area_sqft.astype(int).astype(str)
fmt = rng.random(N)
df["area_sqft"] = np.where(fmt < .25, a + " sqft", np.where(fmt < .32, a.str[:-3] + "," + a.str[-3:], a))
df.loc[df.area_sqft.str.startswith(","), "area_sqft"] = df.area_sqft.str.lstrip(",")
for col, r in [("bathrooms", .03), ("facing", .06), ("furnishing", .02), ("dist_metro_km", .015), ("age_years", .01)]:
    df.loc[rng.random(N) < r, col] = np.nan
m = rng.random(N) < .004; df.loc[m, "price_lakh"] = (df.loc[m, "price_lakh"] * 1e5).round(0)   # entered in rupees
df.loc[rng.choice(N, 6, replace=False), "price_lakh"] = 0                                         # missing as zero
df.loc[rng.choice(N, 5, replace=False), "area_sqft"] = ["12", "45", "99999", "0", "150000"]       # impossible
m = rng.random(N) < .03; df.loc[m, "city"] = df.loc[m, "city"].str.upper()
m = rng.random(N) < .02; df.loc[m, "city"] = df.loc[m, "city"].replace({"Bengaluru": "Bangalore", "BENGALURU": "Bangalore"})
dups = df.sample(160, random_state=1).copy(); dups["listing_id"] = [f"L{i:06d}" for i in range(N + 1, N + 161)]
df = pd.concat([df, dups], ignore_index=True).sample(frac=1, random_state=2).reset_index(drop=True)

OUT.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT, index=False)
print(f"wrote {len(df):,} rows -> {OUT}")
