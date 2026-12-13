"""
predict.py - estimate the fair price of a home with the saved model.

Usage:
  python src/predict.py --city Hyderabad --locality Gachibowli --tier Prime --bhk 3 --area 1650
  python src/predict.py --csv new_listings.csv          # batch: writes new_listings_predicted.csv

new_listings.csv needs the same columns as data/raw/house_listings_raw.csv (price_lakh optional).
"""
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = joblib.load(ROOT / "models" / "house_price_lgbm.joblib")
MODEL, NUM, CAT = BUNDLE["model"], BUNDLE["num"], BUNDLE["cat"]

DEFAULTS = dict(bathrooms=2, floor=3, total_floors=12, age_years=3, parking_slots=1, dist_it_hub_km=8.0, dist_metro_km=3.0,
                gym=1, swimming_pool=0, clubhouse=1, power_backup=1, gated_security=1, status="Ready to Move",
                furnishing="Semi-Furnished", builder_grade="Regional", facing="East", property_type="Apartment",
                listed_on="2024-12-01")


def prepare(d: pd.DataFrame) -> pd.DataFrame:
    """Same cleaning and feature engineering as the notebook."""
    d = d.copy()
    d["city"] = d.city.str.title().replace({"Bangalore": "Bengaluru"})
    d["bhk"] = d.bhk.astype(str).str.extract(r"(\d+)").astype(int)
    d["area_sqft"] = d.area_sqft.astype(str).str.replace(",", "").str.extract(r"([\d.]+)")[0].astype(float)
    d["listed_on"] = pd.to_datetime(d.listed_on)
    d["area_per_bhk"] = d.area_sqft / d.bhk
    d["rel_floor"] = np.where(d.total_floors > 0, d.floor / d.total_floors, 0)
    d["is_ground_floor"] = (d.floor == 0).astype(int)
    d["is_high_rise"] = (d.total_floors >= 12).astype(int)
    d["amenity_score"] = d[["gym", "swimming_pool", "clubhouse", "power_backup", "gated_security"]].sum(axis=1)
    d["near_metro"] = (d.dist_metro_km < 1.5).astype(float).where(d.dist_metro_km.notna())
    d["log_area"] = np.log(d.area_sqft)
    d["listing_month"] = (d.listed_on.dt.year - 2023) * 12 + d.listed_on.dt.month
    return d[NUM + CAT]


def predict(d: pd.DataFrame) -> np.ndarray:
    return MODEL.predict(prepare(d))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Fair price estimate (INR lakh)")
    ap.add_argument("--csv")
    ap.add_argument("--city", default="Hyderabad"); ap.add_argument("--locality", default="Gachibowli")
    ap.add_argument("--tier", default="Prime", choices=["Prime", "Mid", "Outer"])
    ap.add_argument("--type", default="Apartment", choices=["Apartment", "Independent House", "Villa"])
    ap.add_argument("--bhk", type=int, default=2); ap.add_argument("--area", type=float, default=1200)
    ap.add_argument("--age", type=int, default=3); ap.add_argument("--asking", type=float, help="asking price in lakh, to get a verdict")
    a = ap.parse_args()

    if a.csv:
        new = pd.read_csv(a.csv)
        new["predicted_lakh"] = predict(new).round(2)
        if "price_lakh" in new:
            gap = (new.price_lakh - new.predicted_lakh) / new.predicted_lakh * 100
            new["verdict"] = np.select([gap > 15, gap < -15], ["Over-priced", "Good deal"], "Fair")
        out = Path(a.csv).with_name(Path(a.csv).stem + "_predicted.csv")
        new.to_csv(out, index=False); print("wrote", out)
    else:
        row = {**DEFAULTS, "city": a.city, "locality": a.locality, "locality_tier": a.tier, "property_type": a.type,
               "bhk": a.bhk, "area_sqft": a.area, "age_years": a.age, "bathrooms": max(1, a.bhk)}
        p = predict(pd.DataFrame([row]))[0]
        print(f"Fair price estimate: ₹{p:.1f} lakh  (typical error ±{BUNDLE['metrics']['MAPE_%']:.0f}%)")
        if a.asking:
            gap = (a.asking - p) / p * 100
            print(f"Asking ₹{a.asking:.1f} lakh is {gap:+.1f}% vs fair price -> "
                  + ("Over-priced" if gap > 15 else "Good deal" if gap < -15 else "Fair"))
