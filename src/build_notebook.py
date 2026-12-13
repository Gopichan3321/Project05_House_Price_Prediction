"""Builds notebooks/house_price_prediction.ipynb (then executed with nbconvert)."""
import nbformat as nbf
from pathlib import Path

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# 🏠 House Price Prediction: Python + Machine Learning
**Project 5 of 10 · Data Analytics Portfolio**

**Business goal:** a property portal wants an automated **"Fair Price Estimate"** for every listing in Hyderabad, Bengaluru, Pune and Chennai. Buyers can then spot over-priced homes, and sellers get a data-backed asking price.

**ML workflow**

| Step | What we do |
|---|---|
| 1-2 | Audit and clean raw listings (text units, wrong price units, duplicates, impossible values) |
| 3 | EDA: what moves price? |
| 4 | Feature engineering |
| 5 | Train/test split + leak-free scikit-learn `Pipeline` |
| 6 | Compare 7 models with 5-fold cross-validation |
| 7 | Hyperparameter tuning (RandomizedSearchCV) |
| 8 | Final test-set evaluation + error analysis |
| 9 | Explainability: SHAP + permutation importance |
| 10 | Save the model, then a business use case: flag over-priced listings |

**Target:** `price_lakh` (INR lakhs). We model **log(price)**, because prices are right-skewed and errors scale with price.
""")

code("""
import pandas as pd, numpy as np, re, time, json, joblib, warnings
import matplotlib.pyplot as plt, seaborn as sns
from pathlib import Path
from sklearn.model_selection import train_test_split, KFold, cross_validate, RandomizedSearchCV
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, mean_absolute_percentage_error
from sklearn.inspection import permutation_importance
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
import shap
warnings.filterwarnings("ignore")

BASE = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
IMG, MODELS = BASE / "images", BASE / "models"; IMG.mkdir(exist_ok=True); MODELS.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid")
BRICK, SAND, SLATE, OLIVE, GREY = "#B5482E", "#E9C46A", "#264653", "#6A994E", "#A3A9AE"
SEED = 42
def save(fig, name):
    fig.tight_layout(); fig.savefig(IMG / f"{name}.png", dpi=150); plt.show()

raw = pd.read_csv(BASE / "data/raw/house_listings_raw.csv")
print(raw.shape); raw.head(3)
""")

md("## 1. Data quality audit")
code("""
print("Duplicate listings (same property, new ID):", raw.drop(columns="listing_id").duplicated().sum())
print("City spellings:", sorted(raw.city.unique()))
print("BHK examples:", raw.bhk.unique()[:8])
print("Area examples:", raw.area_sqft.sample(8, random_state=1).tolist())
print("Price = 0:", (raw.price_lakh == 0).sum(), "| price > 5,000 lakh (entered in rupees):", (raw.price_lakh > 5000).sum())
raw.isna().sum()[raw.isna().sum() > 0]
""")

md("## 2. Cleaning")
code("""
df = raw.copy()
df["city"] = df.city.str.title().replace({"Bangalore": "Bengaluru"})
df["bhk"] = df.bhk.astype(str).str.extract(r"(\\d+)").astype(int)
df["area_sqft"] = df.area_sqft.astype(str).str.replace(",", "").str.extract(r"([\\d.]+)")[0].astype(float)

n0 = len(df)
df = df.drop_duplicates(subset=[c for c in df.columns if c != "listing_id"])
n_dup = n0 - len(df)
df.loc[df.price_lakh > 5000, "price_lakh"] = df.price_lakh / 1e5                 # rupees -> lakhs
bad = (df.price_lakh <= 0) | (~df.area_sqft.between(250, 10000))
df = df[~bad].copy()
df["listed_on"] = pd.to_datetime(df.listed_on)
print(f"Removed {n_dup} duplicates and {bad.sum()} rows with impossible price/area -> {len(df):,} clean listings")
print("Remaining missing values (handled inside the ML pipeline, not here, to avoid leakage):")
df.isna().sum()[df.isna().sum() > 0]
""")
md("""
> **Why impute inside the pipeline?** If we filled missing values with medians computed on the *whole* dataset, information from the test set would leak into training. The `SimpleImputer` inside the pipeline learns medians from the training folds only.
""")

md("## 3. Exploratory data analysis")
code("""
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
sns.histplot(df.price_lakh, bins=60, color=BRICK, ax=ax[0]); ax[0].set_title("Price (₹ lakh): right-skewed", loc="left", fontweight="bold")
sns.histplot(np.log1p(df.price_lakh), bins=60, color=SLATE, ax=ax[1]); ax[1].set_title("log(price): close to normal → model this", loc="left", fontweight="bold")
save(fig, "01_price_distribution")
print(df.price_lakh.describe().round(1))
""")
code("""
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
order = df.groupby("city").price_lakh.median().sort_values(ascending=False).index
sns.boxplot(data=df, x="city", y="price_lakh", hue="locality_tier", order=order, hue_order=["Prime", "Mid", "Outer"],
            palette=[BRICK, SAND, GREY], showfliers=False, ax=ax[0])
ax[0].set_title("Price by city and locality tier", loc="left", fontweight="bold"); ax[0].set_ylabel("₹ lakh")
sample = df.sample(3000, random_state=1)
sns.scatterplot(data=sample, x="area_sqft", y="price_lakh", hue="property_type", alpha=.4, s=12, palette=[SLATE, SAND, BRICK], ax=ax[1])
ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_title("Price vs area (log-log)", loc="left", fontweight="bold")
save(fig, "02_city_tier_area")
""")
code("""
num_cols = ["price_lakh", "area_sqft", "bhk", "bathrooms", "age_years", "dist_it_hub_km", "dist_metro_km", "parking_slots", "floor", "total_floors"]
fig, ax = plt.subplots(figsize=(8, 6.5))
sns.heatmap(df[num_cols].corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax, square=True, cbar_kws={"shrink": .7})
ax.set_title("Correlation of numeric features", loc="left", fontweight="bold")
save(fig, "03_correlation")
""")
md("Area is the dominant driver (r ≈ 0.7), but **location** (city, tier, distance to IT hubs) explains most of what remains. Those relationships are non-linear, so tree models should beat linear regression.")

md("## 4. Feature engineering")
code("""
def add_features(d):
    d = d.copy()
    d["area_per_bhk"] = d.area_sqft / d.bhk
    d["rel_floor"] = np.where(d.total_floors > 0, d.floor / d.total_floors, 0)
    d["is_ground_floor"] = (d.floor == 0).astype(int)
    d["is_high_rise"] = (d.total_floors >= 12).astype(int)
    d["amenity_score"] = d[["gym", "swimming_pool", "clubhouse", "power_backup", "gated_security"]].sum(axis=1)
    d["near_metro"] = (d.dist_metro_km < 1.5).astype(float).where(d.dist_metro_km.notna())
    d["log_area"] = np.log(d.area_sqft)
    d["listing_month"] = (d.listed_on.dt.year - 2023) * 12 + d.listed_on.dt.month   # market-trend proxy
    return d

df = add_features(df)
NUM = ["area_sqft", "log_area", "bhk", "bathrooms", "floor", "total_floors", "age_years", "parking_slots", "dist_it_hub_km", "dist_metro_km",
       "area_per_bhk", "rel_floor", "is_ground_floor", "is_high_rise", "amenity_score", "near_metro", "listing_month",
       "gym", "swimming_pool", "clubhouse", "power_backup", "gated_security"]
CAT = ["city", "locality", "locality_tier", "property_type", "status", "furnishing", "builder_grade", "facing"]
TARGET = "price_lakh"
print(f"{len(NUM)} numeric + {len(CAT)} categorical features")
df.to_csv(BASE / "data/house_listings_clean.csv", index=False)
""")
md("`price_per_sqft` would be a perfect predictor, but it's computed **from the target**, so it's deliberately left out (that would be **target leakage**).")

md("## 5. Train/test split and preprocessing pipeline")
code("""
X, y = df[NUM + CAT], df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=df.city)
print(f"Train {X_train.shape}, Test {X_test.shape}")

def preprocessor(scale=True):
    num = [("impute", SimpleImputer(strategy="median"))] + ([("scale", StandardScaler())] if scale else [])
    return ColumnTransformer([
        ("num", Pipeline(num), NUM),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CAT),
    ])

def make_model(est, scale=True):
    # model log(price), report errors back in lakhs
    return TransformedTargetRegressor(regressor=Pipeline([("prep", preprocessor(scale)), ("model", est)]),
                                      func=np.log1p, inverse_func=np.expm1)
""")

md("## 6. Model comparison: 5-fold cross-validation")
code("""
candidates = {
    "Baseline (median)": make_model(DummyRegressor(strategy="median")),
    "Linear Regression": make_model(LinearRegression()),
    "Ridge (α=1)": make_model(Ridge(alpha=1.0)),
    "Decision Tree": make_model(DecisionTreeRegressor(max_depth=12, min_samples_leaf=5, random_state=SEED), scale=False),
    "Random Forest": make_model(RandomForestRegressor(n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=SEED), scale=False),
    "XGBoost": make_model(XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=SEED), scale=False),
    "LightGBM": make_model(LGBMRegressor(n_estimators=500, learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=SEED), scale=False),
}
cv = KFold(5, shuffle=True, random_state=SEED)
rows = []
for name, m in candidates.items():
    t = time.time()
    r = cross_validate(m, X_train, y_train, cv=cv, scoring=["neg_root_mean_squared_error", "neg_mean_absolute_error", "r2", "neg_mean_absolute_percentage_error"])
    rows.append([name, -r["test_neg_root_mean_squared_error"].mean(), r["test_neg_root_mean_squared_error"].std(),
                 -r["test_neg_mean_absolute_error"].mean(), r["test_r2"].mean(), -r["test_neg_mean_absolute_percentage_error"].mean() * 100, time.time() - t])
cv_res = pd.DataFrame(rows, columns=["model", "RMSE_lakh", "RMSE_std", "MAE_lakh", "R2", "MAPE_%", "fit_time_s"]).sort_values("RMSE_lakh")
cv_res.round(3)
""")
code("""
fig, ax = plt.subplots(figsize=(9, 4.2))
p = cv_res.sort_values("RMSE_lakh", ascending=False)
bars = ax.barh(p.model, p.RMSE_lakh, xerr=p.RMSE_std, color=[BRICK if m == cv_res.model.iloc[0] else SLATE if "Base" not in m else GREY for m in p.model], capsize=3)
ax.bar_label(bars, fmt="%.1f", padding=8)
ax.set_xlabel("Cross-validated RMSE (₹ lakh), lower is better")
ax.set_title("Model comparison (5-fold CV on the training set)", loc="left", fontweight="bold")
save(fig, "04_model_comparison")
""")
md("Boosted trees win clearly: they capture the non-linear location effects and interactions (for example *prime locality × premium builder*) that linear models miss.")

md("## 7. Hyperparameter tuning (LightGBM)")
code("""
best_name = cv_res.model.iloc[0]
print("Best CV model:", best_name)
tune_base = make_model(LGBMRegressor(verbose=-1, random_state=SEED, subsample_freq=1), scale=False)
grid = {
    "regressor__model__n_estimators": [400, 700, 1000, 1400],
    "regressor__model__learning_rate": [0.02, 0.03, 0.05, 0.08],
    "regressor__model__num_leaves": [15, 31, 63],
    "regressor__model__min_child_samples": [10, 20, 40],
    "regressor__model__subsample": [0.7, 0.85, 1.0],
    "regressor__model__colsample_bytree": [0.6, 0.8, 1.0],
    "regressor__model__reg_lambda": [0, 1, 5],
}
search = RandomizedSearchCV(tune_base, grid, n_iter=25, cv=KFold(3, shuffle=True, random_state=SEED),
                            scoring="neg_root_mean_squared_error", random_state=SEED, n_jobs=1)
t = time.time(); search.fit(X_train, y_train)
print(f"Tuning took {time.time() - t:.0f}s")
print("Best params:", {k.split('__')[-1]: v for k, v in search.best_params_.items()})
print(f"Best CV RMSE: {-search.best_score_:.2f} lakh (untuned LightGBM: {cv_res.set_index('model').loc['LightGBM', 'RMSE_lakh']:.2f})")
""")

md("""
**Tuning result:** the 25-combination search matched the default LightGBM's CV error (≈ 8.4 lakh) rather than beating it. That is a useful finding too: the defaults were already near-optimal. We keep the tuned settings because they are **more regularised** (15 leaves, L2 = 5, 60% of features per tree), which usually generalises better to new listings at the same error.
""")

md("## 8. Final evaluation on the held-out test set")
code("""
final = search.best_estimator_
pred = final.predict(X_test)
def metrics(y, p):
    return {"RMSE_lakh": mean_squared_error(y, p) ** .5, "MAE_lakh": mean_absolute_error(y, p), "R2": r2_score(y, p),
            "MAPE_%": mean_absolute_percentage_error(y, p) * 100, "within_10%": np.mean(np.abs(p - y) / y <= .10) * 100}
lin = candidates["Linear Regression"].fit(X_train, y_train).predict(X_test)
test_res = pd.DataFrame({"Tuned LightGBM": metrics(y_test, pred), "Linear Regression": metrics(y_test, lin),
                         "Baseline (median)": metrics(y_test, np.full(len(y_test), y_train.median()))}).T.round(2)
test_res
""")
code("""
fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
ax[0].scatter(y_test, pred, s=8, alpha=.35, color=SLATE)
lim = [y_test.min(), y_test.max()]; ax[0].plot(lim, lim, color=BRICK, lw=1.5)
ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("Actual (₹ lakh)"); ax[0].set_ylabel("Predicted (₹ lakh)")
ax[0].set_title(f"Predicted vs actual: R² = {r2_score(y_test, pred):.3f}", loc="left", fontweight="bold")
pct_err = (pred - y_test) / y_test * 100
sns.histplot(pct_err.clip(-50, 50), bins=50, color=OLIVE, ax=ax[1]); ax[1].axvline(0, color=BRICK)
ax[1].set_xlabel("Prediction error (%)"); ax[1].set_title(f"{np.mean(np.abs(pct_err) <= 10):.0%} of homes within ±10%", loc="left", fontweight="bold")
save(fig, "05_pred_vs_actual")
""")
code("""
err = X_test.assign(actual=y_test, pred=pred, ape=np.abs(pred - y_test) / y_test * 100)
err["price_band"] = pd.cut(err.actual, [0, 40, 80, 150, 1e4], labels=["< 40L", "40-80L", "80L-1.5Cr", "> 1.5Cr"])
by_city = err.groupby("city").ape.mean().round(1); by_band = err.groupby("price_band", observed=True).ape.mean().round(1)
by_type = err.groupby("property_type").ape.mean().round(1)
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
for a, s, t, c in [(ax[0], by_city, "By city", SLATE), (ax[1], by_band, "By price band", BRICK), (ax[2], by_type, "By property type", OLIVE)]:
    b = a.bar(s.index.astype(str), s.values, color=c); a.bar_label(b, fmt="%.1f%%"); a.set_title(t, loc="left", fontweight="bold"); a.tick_params(axis="x", rotation=15)
ax[0].set_ylabel("Mean absolute % error")
save(fig, "06_error_analysis")
pd.concat([by_city, by_band, by_type], keys=["city", "band", "type"]).to_frame("MAPE_%")
""")

md("## 9. Explainability: why does the model predict what it does?")
code("""
# permutation importance on the ORIGINAL columns (whole pipeline), measured on the test set
pi = permutation_importance(final, X_test, y_test, n_repeats=5, random_state=SEED, scoring="neg_root_mean_squared_error", n_jobs=1)
imp = pd.Series(pi.importances_mean, index=X_test.columns).sort_values(ascending=False)
top = imp.head(12)[::-1]
fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(top.index, top.values, color=[BRICK if v >= top.values[-3:].min() else SLATE for v in top.values])
ax.set_xlabel("Increase in RMSE when shuffled (₹ lakh)")
ax.set_title("Permutation importance: top 12 features", loc="left", fontweight="bold")
save(fig, "07_permutation_importance")
imp.head(12).round(2)
""")
code("""
# SHAP on the tuned LightGBM (log-price space)
pipe = final.regressor_
Xt = pipe.named_steps["prep"].transform(X_test.sample(1500, random_state=SEED))
names = [n.split("__", 1)[1] for n in pipe.named_steps["prep"].get_feature_names_out()]
explainer = shap.TreeExplainer(pipe.named_steps["model"])
sv = explainer.shap_values(Xt)
shap.summary_plot(sv, pd.DataFrame(Xt, columns=names), max_display=15, show=False, plot_size=(9, 6))
plt.title("SHAP summary: impact on log(price)", loc="left", fontweight="bold")
plt.tight_layout(); plt.savefig(IMG / "08_shap_summary.png", dpi=150); plt.show()
""")
md("""
**Reading SHAP:** each dot is one home. Red = high feature value, blue = low. Larger homes (log_area) push the price up the most. Being in an **Outer** tier or **far from IT hubs** pushes it down. Villas, premium builders and swimming pools add a premium. Older homes lose value, but the loss flattens out after about 15 years.
""")

md("## 10. Save the model and business use case: Fair Price Checker")
code("""
joblib.dump({"model": final, "num": NUM, "cat": CAT, "metrics": metrics(y_test, pred)}, MODELS / "house_price_lgbm.joblib")
print("Saved model ->", MODELS / "house_price_lgbm.joblib")

# flag listings asking >15% above the model's fair price
err["gap_%"] = (err.actual - err.pred) / err.pred * 100
err["verdict"] = np.select([err["gap_%"] > 15, err["gap_%"] < -15], ["Over-priced", "Under-priced / good deal"], "Fair")
print(err.verdict.value_counts(normalize=True).mul(100).round(1).to_string())
show = df.loc[err.index, ["listing_id", "city", "locality", "bhk", "area_sqft", "property_type"]].join(err[["actual", "pred", "gap_%", "verdict"]])
show.sort_values("gap_%", ascending=False).head(8).round(1)
""")
code("""
# what-if: same 2BHK flat in different localities
base = X_test.iloc[[0]].copy()
base[["bhk", "area_sqft", "bathrooms", "property_type", "age_years", "builder_grade", "status", "total_floors", "floor"]] = [2, 1150, 2, "Apartment", 3, "Regional", "Ready to Move", 14, 7]
base["log_area"] = np.log(1150); base["area_per_bhk"] = 575; base["rel_floor"] = .5; base["is_high_rise"] = 1; base["is_ground_floor"] = 0
rows = []
for c, l, t, it, me in [("Hyderabad", "Gachibowli", "Prime", 2, 3), ("Hyderabad", "Kompally", "Outer", 22, 8), ("Bengaluru", "Whitefield", "Prime", 2, 2),
                        ("Bengaluru", "Hoskote", "Outer", 18, 18), ("Pune", "Hinjewadi", "Prime", 1, 4), ("Chennai", "Tambaram", "Outer", 18, 3)]:
    b = base.copy(); b[["city", "locality", "locality_tier", "dist_it_hub_km", "dist_metro_km"]] = [c, l, t, it, me]
    b["near_metro"] = float(me < 1.5)
    rows.append([c, l, t, final.predict(b)[0]])
whatif = pd.DataFrame(rows, columns=["city", "locality", "tier", "predicted_lakh"]).round(1)
whatif
""")

md("## 11. Key results")
code("""
m = metrics(y_test, pred)
summary = {
    "n_clean": len(df), "best_model": "LightGBM (tuned)", "cv": cv_res.round(3).to_dict("records"), "test": {k: round(v, 3) for k, v in m.items()},
    "test_table": test_res.reset_index().rename(columns={"index": "model"}).to_dict("records"),
    "best_params": {k.split('__')[-1]: v for k, v in search.best_params_.items()},
    "importance": imp.head(10).round(3).to_dict(), "mape_city": by_city.to_dict(), "mape_band": {str(k): v for k, v in by_band.items()},
    "mape_type": by_type.to_dict(), "verdict": err.verdict.value_counts(normalize=True).mul(100).round(1).to_dict(), "whatif": whatif.to_dict("records"),
    "removed_dups": int(n_dup), "removed_bad": int(bad.sum()), "rupee_fixed": int((raw.price_lakh > 5000).sum()),
}
json.dump(summary, open(BASE / "data/key_results.json", "w"), indent=1, default=float)
print(f"Tuned LightGBM on unseen test data: RMSE ₹{m['RMSE_lakh']:.1f} L · MAE ₹{m['MAE_lakh']:.1f} L · R² {m['R2']:.3f} · MAPE {m['MAPE_%']:.1f}% · {m['within_10%']:.0f}% of homes within ±10%")
""")

nb = nbf.v4.new_notebook(); nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
Path(__file__).resolve().parents[1].joinpath("notebooks/house_price_prediction.ipynb").write_text(nbf.writes(nb))
print("notebook written")
