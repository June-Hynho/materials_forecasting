import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import numpy as np
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4

# ---------------------------------------------------------
# MODEL LOADING FUNCTION
# ---------------------------------------------------------
def load_model(selected_model):
    if selected_model == "Random Forest":
        return pickle.load(open("rf_model.pkl", "rb"))
    else:
        return pickle.load(open("xgb_model.pkl", "rb"))

location_map = {"North":0, "South":1, "East":2, "West":3, "Central":4}
tower_map = {"Lattice":0, "Guyed":1, "Monopole":2}
sub_map = {"AIS":0, "GIS":1}

# ---------------------------------------------------------
# STREAMLIT CONFIG
# ---------------------------------------------------------
st.set_page_config(page_title="Materials Forecasting System", layout="wide")
st.title("Materials Demand Forecasting System")

model_choice = st.sidebar.selectbox("Select Model", ["Random Forest", "XGBoost"])
model = load_model(model_choice)

# ---------------------------------------------------------
# PDF REPORT GENERATOR
# ---------------------------------------------------------
def generate_pdf(pred_value, years, forecast_list):
    styles = getSampleStyleSheet()
    pdf_path = "forecast_report.pdf"
    doc = SimpleDocTemplate(pdf_path, pagesize=A4)
    story = []

    story.append(Paragraph("Materials Demand Forecast Report", styles["Title"]))
    story.append(Spacer(1, 12))
    story.append(Paragraph(f"Model Used: {model_choice}", styles["Normal"]))
    story.append(Spacer(1, 12))
    story.append(Paragraph(f"Single Prediction: {pred_value}", styles["Normal"]))
    story.append(Spacer(1, 12))
    story.append(Paragraph(f"Forecast Duration: {years} years", styles["Normal"]))
    story.append(Spacer(1, 12))
    story.append(Paragraph("Forecast Values (first 20):", styles["Normal"]))
    story.append(Paragraph(str(forecast_list[:20]), styles["Normal"]))

    doc.build(story)
    return pdf_path

# ---------------------------------------------------------
# TABS
# ---------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Single Prediction",
    "Batch Prediction",
    "Trend Graphs",
    "Multi-Year Forecast",
    "Model Comparison"
])

# =========================================================
# TAB 1 — SINGLE PREDICTION
# =========================================================
with tab1:
    st.header("Single Project Prediction")
    col1, col2 = st.columns(2)

    with col1:
        location = st.selectbox("Location", list(location_map.keys()))
        tower = st.selectbox("Tower Type", list(tower_map.keys()))
        substation = st.selectbox("Substation Type", list(sub_map.keys()))

    with col2:
        budget = st.number_input("Budget (crores)", min_value=1.0, value=150.0)
        tax_rate = st.number_input("Tax Rate (%)", min_value=0.0, value=12.0)

        auto_complexity = (budget / 100) + (tax_rate / 10) + \
                          [1,1.2,1.1,0.9,1.3][location_map[location]] + \
                          [1,1.2,0.8][tower_map[tower]]

        complexity = st.number_input("Project Complexity", value=float(auto_complexity))

    year = st.number_input("Year", min_value=2015, max_value=2035, value=2025)
    month = st.number_input("Month", min_value=1, max_value=12, value=1)
    quarter = st.number_input("Quarter", min_value=1, max_value=4, value=1)

    if st.button("Predict", key="predict_single"):
        input_row = pd.DataFrame([{
            "location": location_map[location],
            "tower_type": tower_map[tower],
            "substation_type": sub_map[substation],
            "budget": budget,
            "tax_rate": tax_rate,
            "project_complexity": complexity,
            "year": year,
            "month": month,
            "quarter": quarter
        }])

        pred_value = model.predict(input_row)[0]
        st.write(f"Predicted Material Consumption: {pred_value:.2f}")

# =========================================================
# TAB 2 — BATCH PREDICTION
# =========================================================
with tab2:
    st.header("Batch Prediction (CSV Upload)")
    file = st.file_uploader("Upload CSV File", type=["csv"])

    if file:
        df = pd.read_csv(file)
        df["location"] = df["location"].map(location_map)
        df["tower_type"] = df["tower_type"].map(tower_map)
        df["substation_type"] = df["substation_type"].map(sub_map)

        preds = model.predict(df)
        df["predicted_consumption"] = preds

        st.write(df.head())
        st.download_button(
            "Download Predictions",
            df.to_csv(index=False),
            "batch_predictions.csv"
        )

# =========================================================
# TAB 3 — TREND GRAPHS
# =========================================================
with tab3:
    st.header("Trend Graphs")

    st.subheader("1. Monthly Prediction Trend")
    months = np.arange(1, 13)
    trend_vals = []

    for m in months:
        row = pd.DataFrame([{
            "location": 0,
            "tower_type": 0,
            "substation_type": 0,
            "budget": 200,
            "tax_rate": 12,
            "project_complexity": 6,
            "year": 2025,
            "month": m,
            "quarter": (m - 1)//3 + 1
        }])
        trend_vals.append(model.predict(row)[0])

    fig1, ax1 = plt.subplots(figsize=(8, 4))
    ax1.plot(months, trend_vals, marker='o')
    ax1.set_title("Monthly Trend")
    ax1.set_xlabel("Month")
    ax1.set_ylabel("Consumption")
    st.pyplot(fig1)

    st.subheader("2. Feature Importance")
    try:
        importance = model.feature_importances_
        features = ["location","tower_type","substation_type","budget",
                    "tax_rate","project_complexity","year","month","quarter"]

        fig2, ax2 = plt.subplots(figsize=(8, 4))
        ax2.bar(features, importance)
        plt.xticks(rotation=45)
        ax2.set_title("Feature Importance")
        st.pyplot(fig2)
    except:
        st.write("Feature importance not available for this model.")

# =========================================================
# TAB 4 — MULTI-YEAR FORECAST
# =========================================================
with tab4:
    st.header("Multi-Year Forecast")
    years = st.slider("Forecast Years", 1, 5, value=3)

    total_months = years * 12
    forecast_vals = []
    time_labels = []

    for i in range(1, total_months + 1):
        yr = 2025 + (i // 12)
        mon = (i % 12) or 12
        qtr = (mon - 1)//3 + 1

        row = pd.DataFrame([{
            "location": 0,
            "tower_type": 0,
            "substation_type": 0,
            "budget": 200,
            "tax_rate": 12,
            "project_complexity": 6,
            "year": yr,
            "month": mon,
            "quarter": qtr
        }])

        forecast_vals.append(model.predict(row)[0])
        time_labels.append(f"{yr}-{mon:02d}")

    fig3, ax3 = plt.subplots(figsize=(10, 4))
    ax3.plot(time_labels, forecast_vals, marker='o')
    plt.xticks(rotation=90)
    ax3.set_title(f"{years}-Year Forecast")
    ax3.set_xlabel("Time")
    ax3.set_ylabel("Consumption")
    st.pyplot(fig3)

    if st.button("Generate PDF Report"):
        pdf_file = generate_pdf(0, years, forecast_vals)
        with open(pdf_file, "rb") as f:
            st.download_button("Download PDF", f, "forecast_report.pdf")

# =========================================================
# TAB 5 — MODEL COMPARISON
# =========================================================
with tab5:
    st.header("Model Comparison")

    colA, colB = st.columns(2)
    with colA:
        location_c = st.selectbox("Location", list(location_map.keys()), key="loc_c")
        tower_c = st.selectbox("Tower Type", list(tower_map.keys()), key="tower_c")
        sub_c = st.selectbox("Substation Type", list(sub_map.keys()), key="sub_c")

    with colB:
        budget_c = st.number_input("Budget (crores)", 1.0, value=200.0, key="budget_c")
        tax_c = st.number_input("Tax Rate (%)", 0.0, value=12.0, key="tax_c")
        auto_c = (budget_c/100)+(tax_c/10)+[1,1.2,1.1,0.9,1.3][location_map[location_c]]+[1,1.2,0.8][tower_map[tower_c]]
        complexity_c = st.number_input("Project Complexity", value=float(auto_c), key="comp_c")

    year_c = st.number_input("Year", 2015, 2035, value=2025, key="year_c")
    month_c = st.number_input("Month", 1, 12, value=1, key="month_c")
    quarter_c = st.number_input("Quarter", 1, 4, value=1, key="quarter_c")

    if st.button("Compare Models"):
        input_row = pd.DataFrame([{
            "location": location_map[location_c],
            "tower_type": tower_map[tower_c],
            "substation_type": sub_map[sub_c],
            "budget": budget_c,
            "tax_rate": tax_c,
            "project_complexity": complexity_c,
            "year": year_c,
            "month": month_c,
            "quarter": quarter_c
        }])

        rf = pickle.load(open("rf_model.pkl", "rb"))
        xgb = pickle.load(open("xgb_model.pkl", "rb"))

        rf_pred = rf.predict(input_row)[0]
        xgb_pred = xgb.predict(input_row)[0]

        st.write(f"Random Forest Prediction: {rf_pred:.2f}")
        st.write(f"XGBoost Prediction: {xgb_pred:.2f}")
        st.write(f"Difference: {abs(rf_pred - xgb_pred):.4f}")

        months = np.arange(1, 13)
        rf_vals = []
        xgb_vals = []

        for m in months:
            row = pd.DataFrame([{
                "location": location_map[location_c],
                "tower_type": tower_map[tower_c],
                "substation_type": sub_map[sub_c],
                "budget": budget_c,
                "tax_rate": tax_c,
                "project_complexity": complexity_c,
                "year": year_c,
                "month": m,
                "quarter": (m - 1)//3 + 1
            }])

            rf_vals.append(rf.predict(row)[0])
            xgb_vals.append(xgb.predict(row)[0])

        fig_cmp, ax_cmp = plt.subplots(figsize=(10,4))
        ax_cmp.plot(months, rf_vals, marker='o', label="Random Forest")
        ax_cmp.plot(months, xgb_vals, marker='o', label="XGBoost")
        ax_cmp.set_title("12-Month Model Comparison")
        ax_cmp.set_xlabel("Month")
        ax_cmp.set_ylabel("Consumption")
        ax_cmp.legend()
        st.pyplot(fig_cmp)
