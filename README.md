# AI Product Failure & Warranty Analytics Platform

A production-grade Streamlit application for analyzing consumer electronics
return, failure, and warranty data — with real machine learning, a hybrid
AI assistant, group benchmarking, and one-click executive PDF reporting.

## 1. Setup

```bash
# 1. Create a virtual environment (recommended)
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # macOS/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
streamlit run app.py
```

The app will open at `http://localhost:8501`.

## 2. Directory Structure

```
AI_Product_Failure_Analytics/
├── app.py                   # Main Streamlit app & page routing
├── requirements.txt
├── README.md
├── .streamlit/config.toml   # Dark SaaS theme
├── data/sample_dataset.csv  # Bundled synthetic fallback dataset
└── src/
    ├── data_utils.py        # Cleaning, warranty logic, PDF generator
    ├── ml_engine.py          # scikit-learn training pipelines
    └── chatbot.py            # Hybrid query router + LLM integrations
```

## 3. Feature Guide

### 📊 Executive Overview
High-level KPI cards (Total Failures, Avg Repair Cost, Warranty Ratio, Avg
Satisfaction) plus interactive Plotly charts: failures by category, repair
cost distribution, cost by brand, warranty split, and a cost-vs-age trend line.

### 🤖 Machine Learning Training
- **Classification**: `RandomForestClassifier` predicts `Warranty_Covered`
  (1/0) from brand, category, failure mode, usage age, cost, and rating.
  Reports Accuracy/Precision/Recall/F1, a confusion matrix, and feature
  importances on a true 80/20 held-out split. If accuracy lands near 50%,
  the app explicitly flags that the features show weak correlation with
  the outcome rather than overstating model quality.
- **Regression**: `RandomForestRegressor` estimates `Repair_Cost_USD` from
  category, usage age, failure type, and rating. Reports R², MAE, RMSE, an
  actual-vs-predicted scatter plot, and feature importances.

### ⚖️ Group Benchmark
Pick `Brand` or `Product_Category`, choose any two groups (e.g. Apple vs.
Samsung), and get side-by-side cards for avg repair cost, warranty coverage
rate, avg satisfaction, and top failure mode — plus grouped bar charts.

### 💬 AI Assistant & Insights
A hybrid chatbot:
1. First tries **local pattern matching** on the live DataFrame for
   structural questions (failure rates, average costs, top failure modes,
   highest/lowest ratings, warranty rate) — instant and 100% accurate.
2. If nothing matches, it calls whichever LLM provider has a valid key
   (OpenAI → Gemini → Claude, in that order).
3. If no key is configured, it returns structured guidance instead of
   failing or hallucinating.

### 📥 Export & Reports
- One-click **executive PDF** (reportlab) with KPIs, table summary, and
  strategic takeaways — wrapped in defensive error handling so it never
  crashes the UI.
- CSV and Excel export of the cleaned dataset.

### 🔑 API Settings
Manage OpenAI, Gemini, and Claude keys for the current session only
(`st.session_state`, never written to disk). Each provider has a **Test
Connection** button that pings the API and shows ✅/❌ without crashing on
invalid keys or quota errors.

## 4. Data Format

Upload a CSV/Excel file with columns:
`Failure_ID, Brand, Product_Category, Usage_Age_Months, Failure_Mode,
Repair_Cost_USD, Customer_Rating, Warranty_Status`

Missing columns, missing IDs, messy `Warranty_Status` values (`Yes/No/1/0/
True/False/Under Warranty/Expired/Voided`), and non-numeric cost/rating
values are all auto-repaired by the sanitization engine. If no file is
uploaded, the app falls back to the bundled synthetic sample dataset.

## 5. Notes on API Keys

- Get an OpenAI key at https://platform.openai.com/api-keys
- Get a Gemini key at https://aistudio.google.com/app/apikey
- Get an Anthropic key at https://console.anthropic.com/settings/keys

Keys are optional — the Live Dataset Query Engine covers most structural
questions without needing any external API.
