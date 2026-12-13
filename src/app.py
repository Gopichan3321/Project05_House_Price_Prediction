"""
app.py - Streamlit "Fair Price Checker" demo.

Run:  pip install streamlit
      streamlit run src/app.py
"""
import sys
from pathlib import Path
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))
from predict import predict, DEFAULTS, BUNDLE  # noqa: E402

LOCALITIES = {
    "Hyderabad": {"Gachibowli": "Prime", "Kondapur": "Prime", "Madhapur": "Prime", "Kukatpally": "Mid", "Miyapur": "Mid",
                  "Manikonda": "Mid", "Kompally": "Outer", "LB Nagar": "Outer", "Shamshabad": "Outer"},
    "Bengaluru": {"Whitefield": "Prime", "Koramangala": "Prime", "Indiranagar": "Prime", "HSR Layout": "Mid", "Electronic City": "Mid",
                  "Hebbal": "Mid", "Sarjapur Road": "Outer", "Yelahanka": "Outer", "Hoskote": "Outer"},
    "Pune": {"Hinjewadi": "Prime", "Baner": "Prime", "Koregaon Park": "Prime", "Wakad": "Mid", "Kharadi": "Mid", "Hadapsar": "Mid",
             "Undri": "Outer", "Talegaon": "Outer", "Wagholi": "Outer"},
    "Chennai": {"OMR Thoraipakkam": "Prime", "Anna Nagar": "Prime", "Adyar": "Prime", "Velachery": "Mid", "Porur": "Mid",
                "Pallikaranai": "Mid", "Tambaram": "Outer", "Guduvanchery": "Outer", "Avadi": "Outer"},
}

st.set_page_config(page_title="Fair Price Checker", page_icon="🏠")
st.title("🏠 Fair Price Checker")
st.caption(f"LightGBM model · test R² {BUNDLE['metrics']['R2']:.3f} · typical error ±{BUNDLE['metrics']['MAPE_%']:.0f}%")

c1, c2 = st.columns(2)
city = c1.selectbox("City", list(LOCALITIES))
locality = c2.selectbox("Locality", list(LOCALITIES[city]))
ptype = c1.selectbox("Property type", ["Apartment", "Independent House", "Villa"])
bhk = c2.slider("BHK", 1, 5, 2)
area = c1.number_input("Area (sq ft)", 350, 6000, 1200, step=50)
age = c2.slider("Age (years)", 0, 35, 3)
builder = c1.selectbox("Builder grade", ["Local", "Regional", "Premium"], index=1)
furnishing = c2.selectbox("Furnishing", ["Unfurnished", "Semi-Furnished", "Furnished"], index=1)
it_km = c1.slider("Distance to IT hub (km)", 0.5, 35.0, 8.0)
metro_km = c2.slider("Distance to metro (km)", 0.2, 30.0, 3.0)
pool = c1.checkbox("Swimming pool"); gym = c2.checkbox("Gym", value=True)
asking = st.number_input("Asking price (₹ lakh), optional", 0.0, 2000.0, 0.0)

row = {**DEFAULTS, "city": city, "locality": locality, "locality_tier": LOCALITIES[city][locality], "property_type": ptype,
       "bhk": bhk, "area_sqft": area, "age_years": age, "bathrooms": bhk, "builder_grade": builder, "furnishing": furnishing,
       "dist_it_hub_km": it_km, "dist_metro_km": metro_km, "swimming_pool": int(pool), "gym": int(gym),
       "status": "Ready to Move" if age > 0 else "Under Construction",
       "total_floors": 14 if ptype == "Apartment" else 2, "floor": 6 if ptype == "Apartment" else 0}
price = predict(pd.DataFrame([row]))[0]
st.metric("Fair price estimate", f"₹{price:,.1f} lakh", help="Model estimate; actual deals vary")
if asking > 0:
    gap = (asking - price) / price * 100
    verdict = "🔴 Over-priced" if gap > 15 else "🟢 Good deal" if gap < -15 else "🟡 Fair"
    st.subheader(f"{verdict}  ({gap:+.1f}% vs estimate)")
