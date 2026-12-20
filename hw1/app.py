import pickle
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st


folder = Path(__file__).resolve().parent
cars = pd.read_csv(folder / "cars.csv")
with open(folder / "model.pickle", "rb") as file:
    model = pickle.load(file)

st.set_page_config(page_title="Used car prices", layout="wide")
st.title("Used car prices")
st.caption("India · Historical prices in rupees · Ridge regression")
estimate, data, weights = st.tabs(["Estimate", "Training data", "Model weights"])

with estimate:
    left, middle, right = st.columns(3, gap="large")
    car = {}
    with left:
        st.subheader("Vehicle")
        car["year"] = st.number_input("Year", int(cars.year.min()), int(cars.year.max()), 2014)
        car["km_driven"] = st.number_input("Distance (km)", 0, value=70000, step=5000)
        car["transmission"] = st.selectbox("Transmission", cars.transmission.unique())
        car["seats"] = st.selectbox("Seats", cars.seats.value_counts().index)
        car["owner"] = st.selectbox("Owner", cars.owner.unique())

    with middle:
        st.subheader("Engine and seller")
        car["fuel"] = st.selectbox("Fuel", cars.fuel.unique())
        unit = "km/kg" if car["fuel"] in ["CNG", "LPG"] else "km/l"
        car["mileage"] = st.number_input(f"Fuel efficiency ({unit})", 0.0, value=19.37, step=0.1)
        car["engine"] = st.number_input("Engine size (cc)", 1, value=1248, step=100)
        car["max_power"] = st.number_input("Power (bhp)", 0.0, value=81.86, step=5.0)
        car["seller_type"] = st.selectbox("Seller", cars.seller_type.unique())

    with right:
        price = model.predict(pd.DataFrame([car]))[0]
        with st.container(border=True):
            st.metric("Estimated price", f"₹{price:,.0f}" if price > 0 else "Unavailable")
            if price <= 0:
                st.warning("The model returned a non-positive price. Check the inputs.")
            for key, label in [("km_driven", "Distance"), ("mileage", "Fuel efficiency"),
                               ("engine", "Engine size"), ("max_power", "Power")]:
                if not cars[key].min() <= car[key] <= cars[key].max():
                    st.warning(f"{label} is outside the training range.")
            st.caption("The estimate updates when you change an input.")
            st.divider()
            st.metric("Median training price", f"₹{cars.selling_price.median():,.0f}")
            st.caption("The model does not see the brand, trim or condition of the car.")

with data:
    st.subheader(f"{len(cars):,} cars after removing duplicates")
    left, right = st.columns(2, gap="large")
    with left:
        st.write("**Price distribution**")
        prices = cars.selling_price
        if not st.checkbox("Include the top 1% of prices"):
            prices = prices[prices <= prices.quantile(0.99)]
        hist = alt.Chart(prices.to_frame()).mark_bar(color="#127a74").encode(
            x=alt.X("selling_price:Q", bin=alt.Bin(maxbins=32), title="Price (₹)"),
            y=alt.Y("count():Q", title="Cars"),
            tooltip=[alt.Tooltip("count():Q", title="Cars")]
        )
        st.altair_chart(hist)
    with right:
        st.write("**Median price by year**")
        group = st.selectbox("Group by", ["transmission", "fuel"], format_func=str.title)
        summary = cars.groupby(["year", group], as_index=False).agg(
            price=("selling_price", "median"), count=("selling_price", "size")
        )
        lines = alt.Chart(summary).mark_line(point=True).encode(
            x=alt.X("year:O", title="Year"),
            y=alt.Y("price:Q", title="Median price (₹)"),
            color=alt.Color(group, title=group.title()),
            tooltip=["year", group, alt.Tooltip("price", title="Median price (₹)", format=",.0f"),
                     alt.Tooltip("count", title="Cars")]
        )
        st.altair_chart(lines)
        st.caption("Hover over a point to check how many cars the median represents.")

with weights:
    st.subheader("Change in estimated price")
    st.caption("Numeric features move by one standard deviation. Categories are compared "
               "with CNG, Dealer, Automatic, First Owner and 2 seats.")
    coefficients = pd.DataFrame({
        "Feature": [name.removesuffix(".0").replace("_", " ") for name in model[0].get_feature_names_out()],
        "Weight": model[1].coef_
    })
    bars = alt.Chart(coefficients).mark_bar().encode(
        x=alt.X("Weight:Q", title="Price change (₹)"),
        y=alt.Y("Feature:N", sort="-x", title=None, axis=alt.Axis(labelLimit=280)),
        color=alt.condition(alt.datum.Weight >= 0, alt.value("#127a74"), alt.value("#c85434")),
        tooltip=["Feature", alt.Tooltip("Weight", format="+,.0f")]
    )
    st.altair_chart(bars.properties(height=560))
    st.caption("Weights for rare groups can be unstable. Only four training cars were used for test drives.")
