"""
app.py
------
AI Product Failure & Warranty Analytics Platform
Main Streamlit entry point: page config, sidebar navigation, and routing
across all six dashboard views.

Run with:  streamlit run app.py
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.data_utils import (
    load_dataframe, load_sample_dataset, sanitize_dataframe,
    dataset_summary, generate_executive_pdf,
)
from src.ml_engine import train_classification_model, train_regression_model
from src.chatbot import route_query, test_connection

# ----------------------------------------------------------------------
# PAGE CONFIG & GLOBAL STYLE
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="AI Product Failure & Warranty Analytics",
    page_icon="🛠️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
:root {
    --bg-navy: #0E1117;
    --card-accent: #1E222D;
    --highlight-cyan: #00D4FF;
    --highlight-indigo: #6366F1;
}
.kpi-card {
    background: var(--card-accent);
    border: 1px solid rgba(0, 212, 255, 0.15);
    border-radius: 14px;
    padding: 18px 20px;
    box-shadow: 0 4px 18px rgba(0,0,0,0.35);
}
.kpi-label { font-size: 0.8rem; color: #9AA3B2; text-transform: uppercase; letter-spacing: 0.06em; }
.kpi-value { font-size: 1.6rem; font-weight: 700; color: #FAFAFA; margin-top: 4px; }
.kpi-accent { color: var(--highlight-cyan); }
.section-header {
    font-size: 1.3rem; font-weight: 700; margin-top: 0.4rem; margin-bottom: 0.6rem;
    border-left: 4px solid var(--highlight-indigo); padding-left: 10px;
}
.note-box {
    background: rgba(99,102,241,0.08); border: 1px solid rgba(99,102,241,0.35);
    border-radius: 10px; padding: 10px 14px; font-size: 0.9rem; margin-bottom: 6px;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

PLOTLY_TEMPLATE = "plotly_dark"
CHART_COLORS = ["#00D4FF", "#6366F1", "#F97316", "#22C55E", "#EC4899", "#EAB308"]


def kpi_card(label: str, value: str, col):
    col.markdown(
        f"""<div class="kpi-card"><div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div></div>""",
        unsafe_allow_html=True,
    )


# ----------------------------------------------------------------------
# SESSION STATE INITIALIZATION
# ----------------------------------------------------------------------
if "df_raw" not in st.session_state:
    st.session_state.df_raw = None
if "df_clean" not in st.session_state:
    st.session_state.df_clean = None
if "clean_notes" not in st.session_state:
    st.session_state.clean_notes = []
if "data_source_label" not in st.session_state:
    st.session_state.data_source_label = "None"
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
for key in ["openai_key", "gemini_key", "claude_key"]:
    if key not in st.session_state:
        st.session_state[key] = ""

# ----------------------------------------------------------------------
# SIDEBAR: DATA SOURCE + NAVIGATION
# ----------------------------------------------------------------------
st.sidebar.markdown("## 🛠️ Failure & Warranty Analytics")
st.sidebar.caption("AI-powered consumer electronics reliability platform")
st.sidebar.divider()

st.sidebar.markdown("### 📁 Data Source")
uploaded_file = st.sidebar.file_uploader("Upload CSV or Excel", type=["csv", "xlsx", "xls"])

try:
    if uploaded_file is not None:
        df_raw, msg = load_dataframe(uploaded_file)
        if df_raw is not None:
            st.session_state.df_raw = df_raw
            st.session_state.data_source_label = uploaded_file.name
            st.sidebar.success(msg)
        else:
            st.sidebar.error(msg)
            st.sidebar.info("Falling back to bundled sample dataset.")
            st.session_state.df_raw = load_sample_dataset()
            st.session_state.data_source_label = "Sample dataset (fallback)"
    elif st.session_state.df_raw is None:
        st.session_state.df_raw = load_sample_dataset()
        st.session_state.data_source_label = "Sample dataset (default)"
except Exception as e:
    st.sidebar.error(f"Unexpected error loading data: {e}")
    st.session_state.df_raw = load_sample_dataset()
    st.session_state.data_source_label = "Sample dataset (error fallback)"

# Sanitize whenever the raw dataframe changes
try:
    df_clean, notes = sanitize_dataframe(st.session_state.df_raw)
    st.session_state.df_clean = df_clean
    st.session_state.clean_notes = notes
except Exception as e:
    st.sidebar.error(f"Sanitization failed: {e}")
    st.session_state.df_clean = pd.DataFrame()
    st.session_state.clean_notes = ["Sanitization could not be completed."]

st.sidebar.caption(f"Active source: **{st.session_state.data_source_label}**")
with st.sidebar.expander("🔍 Data cleaning notes"):
    for n in st.session_state.clean_notes:
        st.write(f"- {n}")

st.sidebar.divider()
st.sidebar.markdown("### 🧭 Navigation")
page = st.sidebar.radio(
    "Go to",
    [
        "📊 Executive Overview",
        "🤖 Machine Learning Training",
        "⚖️ Group Benchmark",
        "💬 AI Assistant & Insights",
        "📥 Export & Reports",
        "🔑 API Settings",
    ],
    label_visibility="collapsed",
)

df = st.session_state.df_clean

# ========================================================================
# PAGE 1 — EXECUTIVE OVERVIEW
# ========================================================================
if page == "📊 Executive Overview":
    st.markdown("## 📊 Executive Overview")
    st.caption("High-level KPIs and trend analysis across the current dataset.")

    summary = dataset_summary(df)
    c1, c2, c3, c4 = st.columns(4)
    kpi_card("Total Failures", f"{summary['total_records']:,}", c1)
    kpi_card("Avg Repair Cost", f"${summary['avg_cost']:,.2f}", c2)
    kpi_card("Warranty Coverage", f"{summary['warranty_ratio']:.1f}%", c3)
    kpi_card("Avg Satisfaction", f"{summary['avg_rating']:.2f} / 5.0", c4)

    st.markdown("<br>", unsafe_allow_html=True)

    try:
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown('<div class="section-header">Failures by Product Category</div>', unsafe_allow_html=True)
            cat_counts = df["Product_Category"].value_counts().reset_index()
            cat_counts.columns = ["Product_Category", "Count"]
            fig = px.bar(
                cat_counts, x="Product_Category", y="Count",
                color="Product_Category", color_discrete_sequence=CHART_COLORS,
                template=PLOTLY_TEMPLATE,
            )
            fig.update_layout(showlegend=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)

        with col_b:
            st.markdown('<div class="section-header">Repair Cost Distribution</div>', unsafe_allow_html=True)
            fig2 = px.histogram(
                df, x="Repair_Cost_USD", nbins=30, color_discrete_sequence=["#00D4FF"],
                template=PLOTLY_TEMPLATE,
            )
            fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig2, use_container_width=True)

        col_c, col_d = st.columns(2)
        with col_c:
            st.markdown('<div class="section-header">Avg Repair Cost by Brand</div>', unsafe_allow_html=True)
            brand_cost = df.groupby("Brand")["Repair_Cost_USD"].mean().sort_values(ascending=False).reset_index()
            fig3 = px.bar(
                brand_cost, x="Brand", y="Repair_Cost_USD", color="Brand",
                color_discrete_sequence=CHART_COLORS, template=PLOTLY_TEMPLATE,
            )
            fig3.update_layout(showlegend=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig3, use_container_width=True)

        with col_d:
            st.markdown('<div class="section-header">Warranty Coverage Split</div>', unsafe_allow_html=True)
            warranty_counts = df["Warranty_Label"].value_counts().reset_index()
            warranty_counts.columns = ["Warranty_Label", "Count"]
            fig4 = px.pie(
                warranty_counts, names="Warranty_Label", values="Count",
                color_discrete_sequence=["#00D4FF", "#6366F1"], template=PLOTLY_TEMPLATE, hole=0.45,
            )
            fig4.update_layout(paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig4, use_container_width=True)

        st.markdown('<div class="section-header">Repair Cost Trend by Usage Age (Months)</div>', unsafe_allow_html=True)
        trend = df.groupby("Usage_Age_Months")["Repair_Cost_USD"].mean().reset_index()
        fig5 = px.line(
            trend, x="Usage_Age_Months", y="Repair_Cost_USD", markers=True,
            template=PLOTLY_TEMPLATE, color_discrete_sequence=["#00D4FF"],
        )
        fig5.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig5, use_container_width=True)

    except Exception as e:
        st.error(f"Could not render one or more charts: {e}")

    with st.expander("📋 View raw cleaned data"):
        st.dataframe(df, use_container_width=True)

# ========================================================================
# PAGE 2 — MACHINE LEARNING TRAINING
# ========================================================================
elif page == "🤖 Machine Learning Training":
    st.markdown("## 🤖 Machine Learning Training")
    st.caption("Ask the data two questions: will this be covered by warranty, and what will it cost to repair?")

    FRIENDLY_FEATURE_NAMES = {
        "Brand": "Product brand",
        "Product_Category": "Type of product",
        "Failure_Mode": "What broke",
        "Usage_Age_Months": "How long it had been used",
        "Repair_Cost_USD": "How much the repair cost",
        "Customer_Rating": "Customer satisfaction rating",
    }

    def friendly_name(feature: str) -> str:
        return FRIENDLY_FEATURE_NAMES.get(feature, feature.replace("_", " "))

    def classification_quality(acc: float):
        if acc >= 0.85:
            return "Excellent", "🟢", "This is a strong, reliable prediction — you can trust it for most decisions."
        if acc >= 0.70:
            return "Good", "🟢", "This is a solid prediction, useful for guidance — but double-check anything important."
        if acc >= 0.55:
            return "Fair", "🟡", "This is a moderate prediction — treat it as a rough hint rather than a certainty."
        return "Weak", "🔴", "This is close to random guessing — the data doesn't have a strong enough pattern to predict this reliably."

    def regression_quality(r2: float):
        if r2 >= 0.70:
            return "Excellent", "🟢", "The model explains repair cost very well."
        if r2 >= 0.40:
            return "Good", "🟢", "The model explains repair cost reasonably well."
        if r2 >= 0.15:
            return "Fair", "🟡", "The model only weakly explains repair cost — use estimates as a rough ballpark."
        return "Weak", "🔴", "The available data doesn't explain repair cost well — treat any estimate here loosely."

    view_mode = st.radio(
        "View mode",
        ["🟢 Simple (recommended)", "🛠️ Technical"],
        horizontal=True,
        label_visibility="collapsed",
        key="ml_view_mode",
    )
    simple_mode = view_mode.startswith("🟢")

    tab1, tab2 = st.tabs(["🧮 Will it be covered by warranty?", "💰 What will the repair cost?"])

    # ------------------------------------------------------------------
    # TAB 1 — CLASSIFICATION
    # ------------------------------------------------------------------
    with tab1:
        if simple_mode:
            st.write("This checks whether a product's brand, type, and history can predict if it's still under warranty.")
            n_estimators, max_depth_val = 200, None
        else:
            st.markdown("#### Predict Warranty Coverage (Covered vs. Expired/Void)")
            with st.expander("⚙️ Advanced settings", expanded=False):
                col1, col2 = st.columns(2)
                n_estimators = col1.slider("Number of trees (n_estimators)", 50, 500, 200, 50, key="clf_trees")
                max_depth = col2.slider("Max tree depth (0 = unlimited)", 0, 30, 0, 1, key="clf_depth")
                max_depth_val = None if max_depth == 0 else max_depth

        if st.button("🚀 Train Model", type="primary", key="train_clf_btn"):
            with st.spinner("Training the model..."):
                result = train_classification_model(df, n_estimators, max_depth_val)
            if result.get("error"):
                st.error(result["error"])
            else:
                st.session_state["clf_result"] = result

        result = st.session_state.get("clf_result")
        if result:
            label, dot, sentence = classification_quality(result["accuracy"])

            if simple_mode:
                st.markdown(
                    f'''<div class="kpi-card" style="margin-bottom:14px;">
                    <div class="kpi-label">How reliable is this prediction?</div>
                    <div class="kpi-value">{dot} {label} &nbsp; <span style="font-size:1rem;color:#9AA3B2;">
                    ({result["accuracy"]*100:.0f} out of 100 correct)</span></div>
                    </div>''',
                    unsafe_allow_html=True,
                )
                st.markdown(f'<div class="note-box">{sentence}</div>', unsafe_allow_html=True)

                top_factors = list(result["feature_importances"].items())[:3]
                st.markdown("**What mattered most in this prediction:**")
                for feat, _ in top_factors:
                    st.write(f"- {friendly_name(feat)}")

                st.caption(f"Based on {result['n_train'] + result['n_test']} historical records "
                           f"(tested on {result['n_test']} of them held back to check accuracy fairly).")
            else:
                m1, m2, m3, m4 = st.columns(4)
                kpi_card("Accuracy", f"{result['accuracy']*100:.1f}%", m1)
                kpi_card("Precision", f"{result['precision']*100:.1f}%", m2)
                kpi_card("Recall", f"{result['recall']*100:.1f}%", m3)
                kpi_card("F1 Score", f"{result['f1']*100:.1f}%", m4)

                if result.get("honesty_note"):
                    st.markdown(f'<div class="note-box">⚠️ {result["honesty_note"]}</div>', unsafe_allow_html=True)

                st.caption(f"Trained on {result['n_train']} records, tested on {result['n_test']} held-out records.")

                colx, coly = st.columns(2)
                with colx:
                    st.markdown('<div class="section-header">Confusion Matrix</div>', unsafe_allow_html=True)
                    cm = result["confusion_matrix"]
                    fig_cm = go.Figure(data=go.Heatmap(
                        z=cm, x=["Predicted Expired", "Predicted Covered"],
                        y=["Actual Expired", "Actual Covered"],
                        colorscale=[[0, "#1E222D"], [1, "#00D4FF"]], text=cm, texttemplate="%{text}",
                    ))
                    fig_cm.update_layout(template=PLOTLY_TEMPLATE, paper_bgcolor="rgba(0,0,0,0)")
                    st.plotly_chart(fig_cm, use_container_width=True)

                with coly:
                    st.markdown('<div class="section-header">Feature Importance</div>', unsafe_allow_html=True)
                    imp_df = pd.DataFrame(
                        list(result["feature_importances"].items()), columns=["Feature", "Importance"]
                    )
                    fig_imp = px.bar(
                        imp_df, x="Importance", y="Feature", orientation="h",
                        color_discrete_sequence=["#6366F1"], template=PLOTLY_TEMPLATE,
                    )
                    fig_imp.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                    st.plotly_chart(fig_imp, use_container_width=True)
        else:
            st.info("Click **Train Model** above to see whether warranty coverage can be predicted from this data.")

    # ------------------------------------------------------------------
    # TAB 2 — REGRESSION
    # ------------------------------------------------------------------
    with tab2:
        if simple_mode:
            st.write("This estimates roughly how much a repair might cost based on the product and what went wrong.")
            n_estimators_r, max_depth_r_val = 200, None
        else:
            st.markdown("#### Estimate Repair Cost (USD)")
            with st.expander("⚙️ Advanced settings", expanded=False):
                col1, col2 = st.columns(2)
                n_estimators_r = col1.slider("Number of trees (n_estimators)", 50, 500, 200, 50, key="reg_trees")
                max_depth_r = col2.slider("Max tree depth (0 = unlimited)", 0, 30, 0, 1, key="reg_depth")
                max_depth_r_val = None if max_depth_r == 0 else max_depth_r

        if st.button("🚀 Train Model", type="primary", key="train_reg_btn"):
            with st.spinner("Training the model..."):
                result_r = train_regression_model(df, n_estimators_r, max_depth_r_val)
            if result_r.get("error"):
                st.error(result_r["error"])
            else:
                st.session_state["reg_result"] = result_r

        result_r = st.session_state.get("reg_result")
        if result_r:
            label, dot, sentence = regression_quality(result_r["r2"])

            if simple_mode:
                st.markdown(
                    f'''<div class="kpi-card" style="margin-bottom:14px;">
                    <div class="kpi-label">How reliable is this cost estimate?</div>
                    <div class="kpi-value">{dot} {label}</div>
                    </div>''',
                    unsafe_allow_html=True,
                )
                st.markdown(f'<div class="note-box">{sentence}</div>', unsafe_allow_html=True)
                st.write(f"On average, the estimate is off by about **${result_r['mae']:.2f}** from the actual repair cost.")

                top_factors_r = list(result_r["feature_importances"].items())[:3]
                st.markdown("**What mattered most in this estimate:**")
                for feat, _ in top_factors_r:
                    st.write(f"- {friendly_name(feat)}")

                st.caption(f"Based on {result_r['n_train'] + result_r['n_test']} historical records "
                           f"(tested on {result_r['n_test']} of them held back to check accuracy fairly).")
            else:
                m1, m2, m3 = st.columns(3)
                kpi_card("R² Score", f"{result_r['r2']:.3f}", m1)
                kpi_card("MAE", f"${result_r['mae']:.2f}", m2)
                kpi_card("RMSE", f"${result_r['rmse']:.2f}", m3)

                if result_r.get("honesty_note"):
                    st.markdown(f'<div class="note-box">⚠️ {result_r["honesty_note"]}</div>', unsafe_allow_html=True)

                st.caption(f"Trained on {result_r['n_train']} records, tested on {result_r['n_test']} held-out records.")

                colx, coly = st.columns(2)
                with colx:
                    st.markdown('<div class="section-header">Actual vs Predicted</div>', unsafe_allow_html=True)
                    scatter_df = pd.DataFrame({"Actual": result_r["y_test"], "Predicted": result_r["preds"]})
                    fig_sc = px.scatter(
                        scatter_df, x="Actual", y="Predicted", color_discrete_sequence=["#00D4FF"],
                        template=PLOTLY_TEMPLATE,
                    )
                    fig_sc.add_shape(
                        type="line", x0=scatter_df["Actual"].min(), y0=scatter_df["Actual"].min(),
                        x1=scatter_df["Actual"].max(), y1=scatter_df["Actual"].max(),
                        line=dict(color="#F97316", dash="dash"),
                    )
                    fig_sc.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                    st.plotly_chart(fig_sc, use_container_width=True)

                with coly:
                    st.markdown('<div class="section-header">Feature Importance</div>', unsafe_allow_html=True)
                    imp_df_r = pd.DataFrame(
                        list(result_r["feature_importances"].items()), columns=["Feature", "Importance"]
                    )
                    fig_imp_r = px.bar(
                        imp_df_r, x="Importance", y="Feature", orientation="h",
                        color_discrete_sequence=["#6366F1"], template=PLOTLY_TEMPLATE,
                    )
                    fig_imp_r.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                    st.plotly_chart(fig_imp_r, use_container_width=True)
        else:
            st.info("Click **Train Model** above to see a repair cost estimate for this data.")

# ========================================================================
# PAGE 3 — GROUP BENCHMARK
# ========================================================================
elif page == "⚖️ Group Benchmark":
    st.markdown("## ⚖️ Compare Groups")
    st.caption("Side-by-side benchmarking across any categorical dimension.")

    dimension = st.selectbox("Choose a dimension to compare", ["Brand", "Product_Category"])
    options = sorted(df[dimension].unique().tolist())

    if len(options) < 2:
        st.warning("Not enough distinct groups in this dimension to compare.")
    else:
        col1, col2 = st.columns(2)
        group_a = col1.selectbox("Group A", options, index=0)
        group_b = col2.selectbox("Group B", options, index=min(1, len(options) - 1))

        try:
            df_a = df[df[dimension] == group_a]
            df_b = df[df[dimension] == group_b]

            def group_metrics(sub_df):
                return {
                    "avg_cost": sub_df["Repair_Cost_USD"].mean() if len(sub_df) else 0,
                    "warranty_rate": sub_df["Warranty_Covered"].mean() * 100 if len(sub_df) else 0,
                    "avg_rating": sub_df["Customer_Rating"].mean() if len(sub_df) else 0,
                    "top_failure": sub_df["Failure_Mode"].value_counts().idxmax() if len(sub_df) else "N/A",
                }

            metrics_a = group_metrics(df_a)
            metrics_b = group_metrics(df_b)

            st.markdown("<br>", unsafe_allow_html=True)
            colA, colB = st.columns(2)
            with colA:
                st.markdown(f"### 🅰️ {group_a}")
                kpi_card("Avg Repair Cost", f"${metrics_a['avg_cost']:,.2f}", st)
                kpi_card("Warranty Coverage", f"{metrics_a['warranty_rate']:.1f}%", st)
                kpi_card("Avg Satisfaction", f"{metrics_a['avg_rating']:.2f} / 5.0", st)
                kpi_card("Top Failure Mode", metrics_a["top_failure"], st)
            with colB:
                st.markdown(f"### 🅱️ {group_b}")
                kpi_card("Avg Repair Cost", f"${metrics_b['avg_cost']:,.2f}", st)
                kpi_card("Warranty Coverage", f"{metrics_b['warranty_rate']:.1f}%", st)
                kpi_card("Avg Satisfaction", f"{metrics_b['avg_rating']:.2f} / 5.0", st)
                kpi_card("Top Failure Mode", metrics_b["top_failure"], st)

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown('<div class="section-header">Comparative Metrics</div>', unsafe_allow_html=True)

            compare_df = pd.DataFrame({
                "Metric": ["Avg Repair Cost ($)", "Warranty Coverage (%)", "Avg Rating (x20 for scale)"],
                group_a: [metrics_a["avg_cost"], metrics_a["warranty_rate"], metrics_a["avg_rating"] * 20],
                group_b: [metrics_b["avg_cost"], metrics_b["warranty_rate"], metrics_b["avg_rating"] * 20],
            })
            fig = go.Figure()
            fig.add_bar(name=group_a, x=compare_df["Metric"], y=compare_df[group_a], marker_color="#00D4FF")
            fig.add_bar(name=group_b, x=compare_df["Metric"], y=compare_df[group_b], marker_color="#6366F1")
            fig.update_layout(barmode="group", template=PLOTLY_TEMPLATE, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)

            st.markdown('<div class="section-header">Failure Mode Distribution</div>', unsafe_allow_html=True)
            fm_a = df_a["Failure_Mode"].value_counts().reset_index()
            fm_a.columns = ["Failure_Mode", "Count"]
            fm_a["Group"] = group_a
            fm_b = df_b["Failure_Mode"].value_counts().reset_index()
            fm_b.columns = ["Failure_Mode", "Count"]
            fm_b["Group"] = group_b
            fm_combined = pd.concat([fm_a, fm_b])
            fig2 = px.bar(
                fm_combined, x="Failure_Mode", y="Count", color="Group", barmode="group",
                color_discrete_sequence=["#00D4FF", "#6366F1"], template=PLOTLY_TEMPLATE,
            )
            fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig2, use_container_width=True)

        except Exception as e:
            st.error(f"Could not compute comparison: {e}")

# ========================================================================
# PAGE 4 — AI ASSISTANT & INSIGHTS
# ========================================================================
elif page == "💬 AI Assistant & Insights":
    st.markdown("## 💬 AI Assistant & Insights")
    st.caption("Ask questions about your dataset — answered instantly when possible, or via your configured AI provider.")

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_q = st.chat_input("Ask about failure rates, repair costs, ratings, warranty coverage...")
    if user_q:
        st.session_state.chat_history.append({"role": "user", "content": user_q})
        with st.chat_message("user"):
            st.markdown(user_q)
        try:
            answer = route_query(df, user_q, st.session_state)
        except Exception as e:
            answer = f"Something went wrong answering that question: {e}"
        st.session_state.chat_history.append({"role": "assistant", "content": answer})
        with st.chat_message("assistant"):
            st.markdown(answer)

    with st.expander("💡 Example questions"):
        st.write("- What brand has the highest failure rate?")
        st.write("- What is the average repair cost?")
        st.write("- What is the average repair cost by brand?")
        st.write("- What are the most common failure modes?")
        st.write("- Which category has the highest rating?")
        st.write("- What is the warranty coverage rate?")

# ========================================================================
# PAGE 5 — EXPORT & REPORTS
# ========================================================================
elif page == "📥 Export & Reports":
    st.markdown("## 📥 Export & Reports")
    st.caption("Generate an executive PDF summary or export the cleaned dataset.")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-header">📄 Executive PDF Report</div>', unsafe_allow_html=True)
        st.write("A one-page summary with KPIs and strategic takeaways, generated from the current dataset.")
        try:
            pdf_bytes = generate_executive_pdf(df)
            st.download_button(
                "⬇️ Download Executive PDF Report",
                data=pdf_bytes,
                file_name="executive_failure_warranty_report.pdf",
                mime="application/pdf",
                type="primary",
            )
        except Exception as e:
            st.error(f"Could not generate PDF: {e}")

    with col2:
        st.markdown('<div class="section-header">📊 Data Export</div>', unsafe_allow_html=True)
        st.write("Export the cleaned and standardized dataset for offline analysis.")
        try:
            csv_bytes = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download Cleaned Data (CSV)",
                data=csv_bytes,
                file_name="cleaned_failure_warranty_data.csv",
                mime="text/csv",
            )
        except Exception as e:
            st.error(f"Could not export CSV: {e}")

        try:
            import io
            excel_buffer = io.BytesIO()
            with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
                df.to_excel(writer, index=False, sheet_name="Cleaned_Data")
            st.download_button(
                "⬇️ Download Cleaned Data (Excel)",
                data=excel_buffer.getvalue(),
                file_name="cleaned_failure_warranty_data.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        except Exception as e:
            st.info(f"Excel export unavailable: {e}")

# ========================================================================
# PAGE 6 — API SETTINGS
# ========================================================================
elif page == "🔑 API Settings":
    st.markdown("## 🔑 API Settings")
    st.caption("Manage AI provider keys for this session only. Keys are never written to disk.")
    st.info("🔒 Keys are stored in `st.session_state` for this browser session only and are cleared when you close the tab.")

    tab1, tab2, tab3 = st.tabs(["OpenAI (ChatGPT)", "Google Gemini", "Anthropic Claude"])

    with tab1:
        st.session_state.openai_key = st.text_input(
            "OpenAI API Key", value=st.session_state.openai_key, type="password", key="openai_input"
        )
        st.caption("Model used: `gpt-4o-mini`")
        if st.button("Test Connection", key="test_openai"):
            with st.spinner("Pinging OpenAI..."):
                ok, msg = test_connection("OpenAI", st.session_state.openai_key)
            if ok:
                st.success(f"✅ Connected — {msg}")
            else:
                st.error(f"❌ {msg}")

    with tab2:
        st.session_state.gemini_key = st.text_input(
            "Google Gemini API Key", value=st.session_state.gemini_key, type="password", key="gemini_input"
        )
        st.caption("Model used: `gemini-3.5-flash`")
        if st.button("Test Connection", key="test_gemini"):
            with st.spinner("Pinging Gemini..."):
                ok, msg = test_connection("Gemini", st.session_state.gemini_key)
            if ok:
                st.success(f"✅ Connected — {msg}")
            else:
                st.error(f"❌ {msg}")

    with tab3:
        st.session_state.claude_key = st.text_input(
            "Anthropic Claude API Key", value=st.session_state.claude_key, type="password", key="claude_input"
        )
        st.caption("Model used: `claude-haiku-4-5`")
        if st.button("Test Connection", key="test_claude"):
            with st.spinner("Pinging Claude..."):
                ok, msg = test_connection("Claude", st.session_state.claude_key)
            if ok:
                st.success(f"✅ Connected — {msg}")
            else:
                st.error(f"❌ {msg}")

    st.divider()
    st.markdown(
        "If no key is configured for any provider, the **💬 AI Assistant** tab automatically "
        "falls back to the local Live Dataset Query Engine and structured template guidance — "
        "the app never breaks due to a missing key."
    )