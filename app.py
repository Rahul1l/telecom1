import streamlit as st
import pandas as pd
import numpy as np
import re

from sklearn.preprocessing import StandardScaler, MinMaxScaler
from scipy import stats
import matplotlib.pyplot as plt

# -------------------------------------------------
# Streamlit Page Config
# -------------------------------------------------
st.set_page_config(
    page_title="Telecom Churn Analytics",
    layout="wide"
)

st.title("📡 Telecommunications Customer Churn Analysis")
st.write(
    """
    This dashboard automatically performs:
    - Data Cleaning  
    - Feature Engineering  
    - Regex Promo Code Analysis  
    - Normalization & Scaling  
    - Hypothesis Testing (T-Test)  
    - Business Visualizations  
    - Recommendations to Reduce Churn  
    """
)

# -------------------------------------------------
# Upload Dataset
# -------------------------------------------------
uploaded_file = st.file_uploader(
    "📂 Upload Telecom Customer Dataset (CSV)",
    type=["csv"]
)

if uploaded_file:

    # Load Dataset
    df = pd.read_csv(uploaded_file)

    st.subheader("🔍 Raw Dataset Preview")
    st.dataframe(df.head())

    # =================================================
    # 1. DATA CLEANING
    # =================================================
    st.subheader("🧹 Data Cleaning & Transformation")

    # Fill missing numeric values
    numeric_cols = ["Monthly_Charges", "Data_Usage_GB",
                    "Call_Drop_Rate", "Support_Tickets"]

    for col in numeric_cols:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())

    # Standardize categorical columns
    df["Region"] = df["Region"].str.title()
    df["Plan_Type"] = df["Plan_Type"].str.title()

    # Ensure churn is integer
    df["Churn_Status"] = df["Churn_Status"].astype(int)

    st.success("✅ Missing values handled + Text standardized!")

    # =================================================
    # 2. FEATURE ENGINEERING
    # =================================================
    st.subheader("⚙️ Feature Engineering")

    # Monthly Charge Segment (High vs Low)
    df["Charge_Segment"] = pd.cut(
        df["Monthly_Charges"],
        bins=[0, df["Monthly_Charges"].median(),
              df["Monthly_Charges"].max()],
        labels=["Low", "High"]
    )

    # Regex Promo Code Extraction
    df["Promo_Group"] = df["Promo_Code"].apply(
        lambda x: re.findall(r"[A-Z]+\d+", str(x))[0]
        if re.findall(r"[A-Z]+\d+", str(x))
        else "None"
    )

    st.write("Promo groups extracted using Regex:")
    st.dataframe(df[["Promo_Code", "Promo_Group"]].head())

    # =================================================
    # 3. NORMALIZATION & SCALING
    # =================================================
    st.subheader("📏 Normalization & Standardization")

    # StandardScaler for Monthly Charges
    scaler = StandardScaler()
    df["Monthly_Charges_Scaled"] = scaler.fit_transform(
        df[["Monthly_Charges"]]
    )

    # MinMaxScaler for Call Drop Rate
    minmax = MinMaxScaler()
    df["Call_Drop_Normalized"] = minmax.fit_transform(
        df[["Call_Drop_Rate"]]
    )

    st.success("✅ Scaling completed successfully!")

    # =================================================
    # BUSINESS QUESTIONS
    # =================================================
    st.header("📊 Business Analyst Insights")

    # -------------------------------------------------
    # Q1: Highest churn segment
    # -------------------------------------------------
    st.subheader("1️⃣ Which customer segment has the highest churn rate?")

    churn_by_plan = df.groupby("Plan_Type")["Churn_Status"].mean() * 100
    st.write(churn_by_plan)

    fig1, ax1 = plt.subplots()
    churn_by_plan.plot(kind="bar", ax=ax1)
    ax1.set_ylabel("Churn Rate (%)")
    ax1.set_title("Churn Rate by Plan Type")
    st.pyplot(fig1)

    # -------------------------------------------------
    # Q2: High vs Low charges churn (T-test)
    # -------------------------------------------------
    st.subheader("2️⃣ Do high-paying customers churn more? (T-Test)")

    high = df[df["Charge_Segment"] == "High"]["Churn_Status"]
    low = df[df["Charge_Segment"] == "Low"]["Churn_Status"]

    t_stat, p_val = stats.ttest_ind(high, low)

    st.write(f"**T-statistic:** {t_stat:.3f}")
    st.write(f"**P-value:** {p_val:.5f}")

    if p_val < 0.05:
        st.error("✅ Significant churn difference between high and low paying customers.")
    else:
        st.success("❌ No significant churn difference found.")

    # -------------------------------------------------
    # Q3: Call drop rate association
    # -------------------------------------------------
    st.subheader("3️⃣ Is call drop rate strongly associated with churn?")

    churn_call = df.groupby("Churn_Status")["Call_Drop_Rate"].mean()
    st.write(churn_call)

    fig2, ax2 = plt.subplots()
    churn_call.plot(kind="bar", ax=ax2)
    ax2.set_ylabel("Average Call Drop Rate")
    ax2.set_title("Call Drop Rate vs Churn")
    st.pyplot(fig2)

    # -------------------------------------------------
    # Q4: Support tickets comparison
    # -------------------------------------------------
    st.subheader("4️⃣ Do churned customers raise more support tickets?")

    tickets = df.groupby("Churn_Status")["Support_Tickets"].mean()
    st.write(tickets)

    fig3, ax3 = plt.subplots()
    tickets.plot(kind="bar", ax=ax3)
    ax3.set_ylabel("Average Support Tickets")
    ax3.set_title("Support Tickets vs Churn")
    st.pyplot(fig3)

    # -------------------------------------------------
    # Q5: Region churn risk
    # -------------------------------------------------
    st.subheader("5️⃣ Which regions have the highest churn risk?")

    region_churn = df.groupby("Region")["Churn_Status"].mean() * 100
    st.write(region_churn.sort_values(ascending=False))

    fig4, ax4 = plt.subplots()
    region_churn.plot(kind="bar", ax=ax4)
    ax4.set_ylabel("Churn Rate (%)")
    ax4.set_title("Region-wise Churn Risk")
    st.pyplot(fig4)

    # -------------------------------------------------
    # Q6: Promo offers effectiveness
    # -------------------------------------------------
    st.subheader("6️⃣ Are promotional offers helping reduce churn? (Regex Promo Analysis)")

    promo_churn = df.groupby("Promo_Group")["Churn_Status"].mean() * 100
    st.write(promo_churn.sort_values())

    fig5, ax5 = plt.subplots()
    promo_churn.plot(kind="bar", ax=ax5)
    ax5.set_ylabel("Churn Rate (%)")
    ax5.set_title("Promo Offer Effectiveness")
    st.pyplot(fig5)

    # =================================================
    # RECOMMENDATIONS
    # =================================================
    st.header("💡 Top 3 Business Recommendations")

    st.markdown("""
    ✅ **1. Improve Network Quality**  
    Customers experiencing high call drop rates are more likely to churn.  
    Invest in tower upgrades and coverage improvements.

    ✅ **2. Optimize Pricing & Plans**  
    High monthly charge customers may churn more.  
    Offer loyalty discounts and flexible plans.

    ✅ **3. Strengthen Customer Support**  
    Churned customers raise more support tickets.  
    Faster issue resolution and proactive support will reduce churn.
    """)

    st.success("🚀 Analysis Complete! Ready for Streamlit Deployment.")
