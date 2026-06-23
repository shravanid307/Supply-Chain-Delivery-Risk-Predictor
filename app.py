import streamlit as st
import pandas as pd
import pickle
import numpy as np
import sqlite3

# ── Page config
st.set_page_config(
    page_title="Supply Chain Delivery Risk Predictor",
    page_icon="🚚",
    layout="wide"
)

# ── Load model and encoding maps
@st.cache_resource
def load_artifacts():
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('encoding_maps.pkl', 'rb') as f:
        encoding_maps = pickle.load(f)
    return model, encoding_maps

model, encoding_maps = load_artifacts()

# ── Load dropdown options from SQLite
@st.cache_data
def load_options():
    conn = sqlite3.connect('supply_chain.db')
    countries = pd.read_sql("SELECT DISTINCT Order_Country FROM orders ORDER BY Order_Country", conn)['Order_Country'].tolist()
    categories = pd.read_sql("SELECT DISTINCT Category_Name FROM products ORDER BY Category_Name", conn)['Category_Name'].tolist()
    conn.close()
    return countries, categories

countries, categories = load_options()

shipping_modes = ['Standard Class', 'First Class', 'Second Class', 'Same Day']
payment_types  = ['DEBIT', 'CASH', 'TRANSFER', 'PAYMENT']

# ── Header
st.title("🚚 Supply Chain Delivery Risk Predictor")
st.markdown("Predict whether an order will be delivered late based on shipping and product details.")
st.divider()

# ── Layout
col1, col2 = st.columns(2)

with col1:
    st.subheader("📦 Order Details")
    country       = st.selectbox("Destination Country", countries)
    category      = st.selectbox("Product Category", categories)
    product_price = st.number_input("Product Price (USD)", min_value=0.0, max_value=2000.0, value=50.0, step=5.0)
    quantity      = st.number_input("Order Quantity", min_value=1, max_value=5, value=1)
    discount      = st.number_input("Discount Amount (USD)", min_value=0.0, max_value=500.0, value=0.0, step=1.0)

with col2:
    st.subheader("🚛 Shipping Details")
    shipping_mode  = st.selectbox("Shipping Mode", shipping_modes)
    payment_type   = st.selectbox("Payment Type", payment_types)
    scheduled_days = st.slider("Scheduled Shipping Days", min_value=1, max_value=7, value=4)

st.divider()

# ── Predict
if st.button("🔍 Predict Delivery Risk", use_container_width=True):

    encoded_country  = encoding_maps['country'].get(country, encoding_maps['country'].mean())
    encoded_type     = encoding_maps['type'].get(payment_type, encoding_maps['type'].mean())
    encoded_shipping = encoding_maps['shipping_mode'].get(shipping_mode, encoding_maps['shipping_mode'].mean())
    encoded_category = encoding_maps['category'].get(category, encoding_maps['category'].mean())

    input_data = pd.DataFrame([{
        'Order_Country':                  encoded_country,
        'Type':                           encoded_type,
        'Shipping_Mode':                  encoded_shipping,
        'Category_Name':                  encoded_category,
        'Product_Price':                  product_price,
        'Days_for_shipment_(scheduled)':  scheduled_days,
        'Order_Item_Quantity':            quantity,
        'Order_Item_Discount':            discount
    }])

    prediction  = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.subheader("📊 Prediction Result")

    if prediction == 1:
        st.error("⚠️ **HIGH RISK — Late Delivery Likely**")
        st.metric("Late Delivery Probability", f"{probability*100:.1f}%")
        st.markdown("""
        **Possible reasons:**
        - Shipping mode has historically high delays
        - Destination country has poor delivery performance
        - Product category faces supply chain bottlenecks
        """)
    else:
        st.success("✅ **LOW RISK — On-Time Delivery Expected**")
        st.metric("On-Time Probability", f"{(1-probability)*100:.1f}%")
        st.markdown("This order is expected to be delivered on or before the scheduled date.")

# ── EDA Insights
st.divider()
with st.expander("📈 View Key Insights from EDA"):
    st.markdown("""
    **Findings from SQL Analysis:**
    -  Second Class** shipping has the highest avg delay (2.0 days)
    -  Central Asia & Central Africa** face the worst regional delays
    -  Golf Bags & Carts** and **Soccer** are the most delayed categories
    -  Payment type has **no significant impact** on delivery performance
    -  Product price has **no significant impact** on delivery performance
    - 🇮🇳 Within India, **Tier-2 cities** like Tumkur face higher delays than metros
    - 🇨🇦 **Canada** has the best delivery performance globally
    """)