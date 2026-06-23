#  Supply Chain Delivery Risk Predictor
### E-Commerce Delivery Delay Prediction using SQL Analytics & Machine Learning

---

##  What This Project Does

Predicts whether an e-commerce order will be delivered late based on shipping mode, destination country, product category, and order details. Built on **180,000+ supply chain records**. Helps operations teams identify high-risk orders before they ship and take proactive action.

---

##  Dataset

| Property | Details |
|---|---|
| **Source** | Hugging Face — `alalfi/SupplyChainDataset` |
| **Size** | ~180,000 rows, 53 columns |
| **Key Columns** | Order Country, Shipping Mode, Product Category, Delivery Status, Late Delivery Risk, Days for Shipping (Real vs Scheduled) |

---

##  Project Pipeline

| Step | Description |
|---|---|
| **1 — Data Ingestion** | Parse raw CSV and split into 4 relational tables: customers, orders, products, shipments. Load into SQLite. |
| **2 — SQL EDA** | Answer 8 business questions using pure SQL — JOINs, CTEs, window functions, GROUP BY aggregations. |
| **3 — Feature Engineering** | Select 8 predictive features. Apply leak-free target encoding (train-only) for categorical columns. |
| **4 — Model Training** | Train XGBoost Classifier with hyperparameter tuning. |
| **5 — Streamlit App** | Interactive prediction app with live SQLite queries for dropdown options. |

---

##  Model Performance

| Metric | Score |
|---|---|
| **Accuracy** | 72.8% |
| **Precision (Late)** | 85.4% |
| **Recall (Late)** | 60.9% |
| **F1 Score (Late)** | 71.1% |

> XGBoost Classifier — n_estimators=300, max_depth=7

---

##  Key EDA Insights (SQL)

-  **Second Class** shipping has the highest avg delay (2.0 days)
-  **Central Asia & Central Africa** face the worst regional delays
-  **Golf Bags & Carts** and **Soccer** are the most delayed product categories
-  Payment type has **no significant impact** on delivery performance
-  Product price has **no significant impact** on delivery performance
-  Within India, Tier-2 cities like **Tumkur** face higher delays than metros
- 🇨🇦 **Canada** has the best global delivery performance (avg 0.35 days delay)

---

##  Tech Stack

- Python, Pandas, NumPy
- SQLite, SQL (JOINs, CTEs, Window Functions)
- Matplotlib, Seaborn
- Scikit-learn, XGBoost
- Streamlit, Pickle

---

##  How to Run

**1. Clone the repository**
```bash
git clone <https://github.com/shravanid307/Supply-Chain-Delivery-Risk-Predictor.git>
cd supply-chain-risk
```

**2. Install dependencies**
```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost streamlit
```

**3. Run notebooks in order**
data_prep.ipynb → Future_engineering.ipynb → model.ipynb
> This generates model.pkl, encoding_maps.pkl, and supply_chain.db

**4. Launch the app**
```bash
streamlit run app.py
```

**5. Open in browser**
http://localhost:8501

---

##  Notes

- .pkl and .db files are not included due to file size — run notebooks to regenerate them
- Target encoding is calculated **exclusively on training data** to prevent data leakage
- Model accuracy is limited to ~73% due to external delay factors (weather, customs, traffic) not present in the dataset
