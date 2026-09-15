import streamlit as st
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
import plotly.express as px
import os
import json

from dotenv import load_dotenv
from google import genai

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

from rag.rag_engine import run_rag

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Customer Churn AI",
    page_icon="📊",
    layout="wide"
)


# ============================================================
# GEMINI CONFIGURATION
# ============================================================

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if api_key:
    client = genai.Client(api_key=api_key)
else:
    client = None


# ============================================================
# LOAD DATA
# ============================================================

@st.cache_data
def load_data():

    df = pd.read_csv(
        "data_ecommerce_customer_churn.csv"
    )

    return df


df = load_data()


# ============================================================
# DATA PREPROCESSING
# ============================================================

@st.cache_data
def prepare_data(df):

    df = df.copy()

    # --------------------------------------------------------
    # Feature Engineering
    # --------------------------------------------------------

    df["TenureGroup"] = pd.cut(
        df["Tenure"],
        bins=[
            -1,
            6,
            24,
            df["Tenure"].max()
        ],
        labels=[
            "Short",
            "Medium",
            "Long"
        ]
    )

    # --------------------------------------------------------
    # Remove duplicates
    # --------------------------------------------------------

    df = df.drop_duplicates()

    # --------------------------------------------------------
    # Numerical Missing Values
    # --------------------------------------------------------

    numerical_columns = df.select_dtypes(
        include=["int64", "float64"]
    ).columns

    for column in numerical_columns:

        if df[column].isnull().any():

            df[column] = df[column].fillna(
                df[column].median()
            )

    # --------------------------------------------------------
    # Categorical Missing Values
    # --------------------------------------------------------

    categorical_columns = [
        column
        for column in df.columns
        if (
            df[column].dtype == "object"
            or str(df[column].dtype) == "category"
        )
    ]

    for column in categorical_columns:

        if df[column].isnull().any():

            if hasattr(
                df[column].dtype,
                "categories"
            ):

                df[column] = (
                    df[column]
                    .cat
                    .add_categories(["Unknown"])
                )

            df[column] = (
                df[column]
                .fillna("Unknown")
            )

    # --------------------------------------------------------
    # One-Hot Encoding
    # --------------------------------------------------------

    df_encoded = pd.get_dummies(
        df,
        drop_first=True
    )

    # --------------------------------------------------------
    # X and y
    # --------------------------------------------------------

    X = df_encoded.drop(
        "Churn",
        axis=1
    )

    y = df_encoded["Churn"]

    return df, X, y


df_clean, X, y = prepare_data(df)


# ============================================================
# TRAIN RANDOM FOREST
# ============================================================

@st.cache_resource
def train_model(X, y):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    model.fit(
        X_train,
        y_train
    )

    # Test probabilities

    y_test_probability = model.predict_proba(
        X_test
    )[:, 1]

    roc_auc = roc_auc_score(
        y_test,
        y_test_probability
    )

    return (
        model,
        X_train,
        X_test,
        y_train,
        y_test,
        roc_auc
    )


(
    rf_model,
    X_train,
    X_test,
    y_train,
    y_test,
    roc_auc
) = train_model(
    X,
    y
)


# ============================================================
# SHAP EXPLAINER
# ============================================================

def create_shap_explainer(model):

    return shap.TreeExplainer(
        model
    )


explainer = create_shap_explainer(
    rf_model
)


# ============================================================
# CUSTOMER PREDICTIONS
# ============================================================

def generate_customer_predictions(
    model,
    X_data
):

    probabilities = model.predict_proba(
        X_data
    )[:, 1]

    result = pd.DataFrame(
        {
            "Customer Index": X_data.index,
            "Churn Probability": probabilities
        }
    )

    result["Risk Level"] = np.select(
        [
            result["Churn Probability"] >= 0.70,
            result["Churn Probability"] >= 0.40
        ],
        [
            "High",
            "Medium"
        ],
        default="Low"
    )

    return result


customer_predictions = generate_customer_predictions(
    rf_model,
    X_test
)


# ============================================================
# DASHBOARD HEADER
# ============================================================

st.title(
    "📊 Customer Churn AI"
)

st.subheader(
    "AI-Powered Customer Retention Intelligence"
)

st.write(
    "Predict customer churn, understand the reasons behind "
    "the prediction, and generate AI-powered retention actions."
)

st.divider()


# ============================================================
# KPI SECTION
# ============================================================

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.metric(
        "Total Customers",
        f"{len(df_clean):,}"
    )

with col2:

    churn_rate = df_clean["Churn"].mean()

    st.metric(
        "Churn Rate",
        f"{churn_rate:.1%}"
    )

with col3:

    st.metric(
        "Model",
        "Random Forest"
    )

with col4:

    st.metric(
        "ROC-AUC",
        f"{roc_auc:.3f}"
    )


st.divider()


# ============================================================
# CUSTOMER FILTERS
# ============================================================

st.header(
    "🎛️ Customer Filters"
)

filter_col1, filter_col2, filter_col3 = st.columns(3)

with filter_col1:

    risk_filter = st.selectbox(
        "Risk Level",
        [
            "All",
            "High",
            "Medium",
            "Low"
        ]
    )


with filter_col2:

    complaint_filter = st.selectbox(
        "Complaint Status",
        [
            "All",
            "Complaint",
            "No Complaint"
        ]
    )


with filter_col3:

    category_options = (
        df_clean["PreferedOrderCat"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    category_options = sorted(
        category_options
    )

    category_filter = st.selectbox(
        "Order Category",
        ["All"] + category_options
    )


# ============================================================
# FILTER CUSTOMERS
# ============================================================

filtered_customers = customer_predictions.merge(
    df_clean,
    left_on="Customer Index",
    right_index=True,
    how="left"
)


if risk_filter != "All":

    filtered_customers = filtered_customers[
        filtered_customers["Risk Level"]
        == risk_filter
    ]


if complaint_filter == "Complaint":

    filtered_customers = filtered_customers[
        filtered_customers["Complain"] == 1
    ]


elif complaint_filter == "No Complaint":

    filtered_customers = filtered_customers[
        filtered_customers["Complain"] == 0
    ]


if category_filter != "All":

    filtered_customers = filtered_customers[
        filtered_customers[
            "PreferedOrderCat"
        ].astype(str)
        == category_filter
    ]


st.info(
    f"Showing **{len(filtered_customers):,}** "
    "test customers matching the selected filters."
)


# ============================================================
# CUSTOMER RISK ANALYSIS
# ============================================================

st.header(
    "🔍 Customer Risk Analysis"
)


if len(filtered_customers) == 0:

    st.warning(
        "No customers match the selected filters. "
        "Please change the filters."
    )

    st.stop()


customer_options = (
    filtered_customers[
        "Customer Index"
    ]
    .tolist()
)


customer_index = st.selectbox(
    "Select Customer",
    customer_options
)


# ============================================================
# SELECT CUSTOMER
# ============================================================

customer = X_test.loc[
    [customer_index]
]


customer_original_data = df_clean.loc[
    customer_index
]


# ============================================================
# CHURN PREDICTION
# ============================================================

probability = rf_model.predict_proba(
    customer
)[0][1]


prediction = rf_model.predict(
    customer
)[0]


# ============================================================
# RISK LEVEL
# ============================================================

if probability >= 0.70:

    risk_level = "HIGH"

elif probability >= 0.40:

    risk_level = "MEDIUM"

else:

    risk_level = "LOW"


# ============================================================
# SHAP VALUES
# ============================================================

customer_shap = explainer.shap_values(
    customer
)


# ------------------------------------------------------------
# Handle different SHAP versions
# ------------------------------------------------------------

if isinstance(
    customer_shap,
    list
):

    customer_shap_values = (
        customer_shap[1][0]
    )


elif len(
    customer_shap.shape
) == 3:

    customer_shap_values = (
        customer_shap[0, :, 1]
    )


else:

    customer_shap_values = (
        customer_shap[0]
    )


# ============================================================
# CUSTOMER RESULT
# ============================================================

col1, col2, col3 = st.columns(3)


with col1:

    st.subheader(
        "Churn Probability"
    )

    st.metric(
        "Prediction",
        f"{probability:.2%}"
    )


with col2:

    st.subheader(
        "Risk Level"
    )

    if risk_level == "HIGH":

        st.error(
            "🔴 HIGH"
        )

    elif risk_level == "MEDIUM":

        st.warning(
            "🟡 MEDIUM"
        )

    else:

        st.success(
            "🟢 LOW"
        )


with col3:

    st.subheader(
        "Model Prediction"
    )

    if prediction == 1:

        st.error(
            "Customer likely to churn"
        )

    else:

        st.success(
            "Customer likely to stay"
        )


# ============================================================
# CUSTOMER PROFILE
# ============================================================

st.divider()

st.subheader(
    "👤 Customer Profile"
)

profile_col1, profile_col2, profile_col3, profile_col4 = st.columns(4)


with profile_col1:

    st.metric(
        "Tenure",
        f"{customer_original_data['Tenure']:.0f}"
    )


with profile_col2:

    st.metric(
        "Satisfaction",
        f"{customer_original_data['SatisfactionScore']:.0f}"
    )


with profile_col3:

    st.metric(
        "Complaints",
        "Yes"
        if customer_original_data["Complain"] == 1
        else "No"
    )


with profile_col4:

    st.metric(
        "Cashback",
        f"{customer_original_data['CashbackAmount']:.2f}"
    )


# ============================================================
# AI RETENTION INTELLIGENCE
# ============================================================

st.divider()

st.header(
    "🤖 AI Retention Intelligence"
)


# ============================================================
# SHAP DATAFRAME
# ============================================================

shap_df = pd.DataFrame(
    {
        "Feature": X_test.columns,
        "SHAP Value": customer_shap_values,
        "Feature Value": customer.iloc[0].values
    }
)


shap_df["Absolute SHAP"] = (
    shap_df["SHAP Value"].abs()
)


# ============================================================
# TOP SHAP FEATURES
# ============================================================

top_features = (
    shap_df
    .sort_values(
        by="Absolute SHAP",
        ascending=False
    )
    .head(5)
)


# ============================================================
# WHY CUSTOMER IS AT RISK
# ============================================================

st.subheader(
    "Why is this customer at risk?"
)


for _, row in top_features.iterrows():

    if row["SHAP Value"] > 0:

        direction = "increases"
        icon = "🔴"

    else:

        direction = "reduces"
        icon = "🟢"

    st.write(
        f"{icon} **{row['Feature']}** — "
        f"{direction} predicted churn risk "
        f"(SHAP: {row['SHAP Value']:.4f})"
    )


st.caption(
    "SHAP values represent the contribution of each feature "
    "to the model prediction. They do not prove causation."
)


# ============================================================
# SHAP VISUALIZATION
# ============================================================

st.subheader(
    "SHAP Feature Contribution"
)


plot_df = (
    shap_df
    .sort_values(
        by="Absolute SHAP",
        ascending=False
    )
    .head(10)
    .sort_values(
        by="SHAP Value"
    )
)


fig, ax = plt.subplots(
    figsize=(9, 5)
)

ax.barh(
    plot_df["Feature"],
    plot_df["SHAP Value"]
)

ax.axvline(
    x=0,
    linewidth=1
)

ax.set_xlabel(
    "SHAP Value"
)

ax.set_ylabel(
    "Feature"
)

ax.set_title(
    "Factors Influencing Churn Prediction"
)

plt.tight_layout()

st.pyplot(
    fig
)

plt.close(
    fig
)


# ============================================================
# GEMINI AI EVIDENCE
# ============================================================

risk_increasing = (
    top_features[
        top_features["SHAP Value"] > 0
    ]
)


risk_reducing = (
    top_features[
        top_features["SHAP Value"] < 0
    ]
)


llm_evidence = {

    "churn_probability": round(
        float(probability),
        4
    ),

    "risk_level": risk_level,

    "risk_increasing_factors":
        risk_increasing[
            [
                "Feature",
                "Feature Value",
                "SHAP Value"
            ]
        ].to_dict(
            orient="records"
        ),

    "risk_reducing_factors":
        risk_reducing[
            [
                "Feature",
                "Feature Value",
                "SHAP Value"
            ]
        ].to_dict(
            orient="records"
        )
}


# ============================================================
# GEMINI AI EXPLANATION
# ============================================================

st.subheader(
    "🧠 AI Customer Explanation"
)


if client is None:

    st.warning(
        "Gemini API key not found. "
        "Check your .env file."
    )

else:

    explanation_prompt = f"""
You are a customer retention analyst.

Analyze this customer using ONLY the following
machine-learning evidence:

{json.dumps(llm_evidence, indent=2)}

Provide:

1. A short explanation of the customer's churn risk.
2. The main factors contributing to the prediction.
3. A practical business interpretation.
4. One recommended retention action.

Important:
- Do not invent customer information.
- Do not claim SHAP values prove causation.
- SHAP values represent model contribution.
- Keep the response concise and professional.
- Base the explanation only on the supplied evidence.
"""

    if st.button(
        "Generate AI Explanation"
    ):

        with st.spinner(
            "Gemini is analyzing the customer..."
        ):

            try:

                explanation_response = (
                    client.models.generate_content(
                        model="gemini-3.5-flash",
                        contents=explanation_prompt
                    )
                )

                st.success(
                    "AI analysis generated"
                )

                st.markdown(
                    explanation_response.text
                )

            except Exception as e:

                st.error(
                    f"Gemini error: {e}"
                )


# ============================================================
# GEMINI RETENTION RECOMMENDATION
# ============================================================

st.subheader(
    "🎯 AI Retention Recommendation"
)


if client is None:

    st.warning(
        "Gemini API key not found."
    )

else:

    recommendation_prompt = f"""
You are a customer retention strategist.

Use ONLY the following machine-learning evidence:

{json.dumps(llm_evidence, indent=2)}

Create a practical retention recommendation.

Return exactly these sections:

PRIORITY:
Choose High, Medium, or Low.

REASON:
Explain why this customer should receive this priority.

RECOMMENDED ACTION:
Give one specific retention action.

BUSINESS GOAL:
Explain what the company should try to achieve.

RULES:
- Do not invent customer information.
- Do not claim SHAP proves causation.
- SHAP values represent model contribution.
- Keep the recommendation concise.
- Make the action realistic for an e-commerce business.
"""

    if st.button(
        "Generate Retention Recommendation"
    ):

        with st.spinner(
            "Creating retention strategy..."
        ):

            try:

                recommendation_response = (
                    client.models.generate_content(
                        model="gemini-3.5-flash",
                        contents=recommendation_prompt
                    )
                )

                st.success(
                    "Retention strategy generated"
                )

                st.markdown(
                    recommendation_response.text
                )

            except Exception as e:

                st.error(
                    f"Gemini error: {e}"
                )

# =========================================================
# RAG CUSTOMER FEEDBACK INTELLIGENCE
# =========================================================

st.markdown("---")

st.header("🔎 RAG Customer Feedback Intelligence")

st.write(
    "Retrieve similar customer feedback and combine it with "
    "the selected customer's churn-risk indicators to generate "
    "evidence-based retention recommendations."
)

st.info(
    "Retrieved feedback comes from the project's feedback corpus "
    "and represents similar customer experiences. It is not necessarily "
    "feedback from the selected customer."
)

# Prepare SHAP factors
rag_shap_factors = []

for _, row in top_features.iterrows():
    rag_shap_factors.append(
        (
            str(row["Feature"]),
            str(row["Feature Value"])
        )
    )

# Convert churn probability into retention priority
if probability >= 0.70:
    retention_priority = "High"
elif probability >= 0.40:
    retention_priority = "Medium"
else:
    retention_priority = "Low"


# ---------------------------------------------------------
# RAG ANALYSIS BUTTON
# ---------------------------------------------------------

run_rag_analysis = st.button(
    "🔍 Run RAG Retention Analysis",
    type="primary"
)


if run_rag_analysis:

    rag_query = f"""
Customer churn probability: {probability:.2%}

Risk level:
{risk_level}

Retention priority:
{retention_priority}

Top model indicators:
{chr(10).join(
    [
        f"- {feature}: {value}"
        for feature, value in rag_shap_factors
    ]
)}

Retrieve feedback that is semantically relevant to this
customer's churn-risk profile.

Focus on feedback related to:

- customer complaints
- dissatisfaction
- customer service
- delivery problems
- delayed orders
- inactivity
- shopping experience
- cashback or loyalty experience

Important:
The model features are predictive indicators, not proven causes.
Do not assume that a retrieved feedback record belongs to the
selected customer.
"""


    # -----------------------------------------------------
    # RUN RAG
    # -----------------------------------------------------

    with st.spinner(
        "Retrieving feedback and generating AI recommendation..."
    ):

        try:

            rag_result = run_rag(
                customer_probability=float(probability),
                priority=retention_priority,
                shap_factors=rag_shap_factors,
                query=rag_query,
                top_k=3
            )


            # -------------------------------------------------
            # RETRIEVED FEEDBACK
            # -------------------------------------------------

            st.subheader(
                "📚 Similar Customer Feedback"
            )

            retrieved_feedback = rag_result[
                "retrieved_feedback"
            ]


            if retrieved_feedback:

                for i, item in enumerate(
                    retrieved_feedback,
                    start=1
                ):

                    with st.expander(
                        f"Evidence {i} — "
                        f"Similarity: {item['Similarity']:.2f}"
                    ):

                        st.write(
                            f"**Feedback Record ID:** "
                            f"{item['CustomerID']}"
                        )

                        st.write(
                            f"**Feedback:** "
                            f"{item['Feedback']}"
                        )

                        st.write(
                            f"**Similarity Score:** "
                            f"{item['Similarity']:.2f}"
                        )

            else:

                st.info(
                    "No relevant feedback was retrieved."
                )


            # -------------------------------------------------
            # AI RETENTION INTELLIGENCE
            # -------------------------------------------------

            st.subheader(
                "🤖 Evidence-Based Retention Intelligence"
            )

            st.markdown(
                rag_result["recommendation"]
            )


        except Exception as e:

            st.error(
                f"RAG processing failed: {str(e)}"
            )






# ============================================================
# OVERALL CHURN ANALYTICS
# ============================================================

st.divider()

st.header(
    "📊 Overall Churn Analytics"
)


analytics_df = df_clean.copy()


# ============================================================
# CHURN DISTRIBUTION
# ============================================================

st.subheader(
    "Customer Churn Distribution"
)


churn_counts = (
    analytics_df["Churn"]
    .value_counts()
    .rename(
        index={
            0: "Stayed",
            1: "Churned"
        }
    )
    .reset_index()
)


churn_counts.columns = [
    "Customer Status",
    "Customers"
]


fig = px.pie(
    churn_counts,
    names="Customer Status",
    values="Customers",
    title="Stayed vs Churned Customers",
    hole=0.4
)


st.plotly_chart(
    fig,
    use_container_width=True
)


# ============================================================
# CHURN BY TENURE GROUP
# ============================================================

st.subheader(
    "Churn by Tenure Group"
)


tenure_churn = (
    analytics_df
    .groupby(
        "TenureGroup",
        observed=False
    )["Churn"]
    .mean()
    .reset_index()
)


tenure_churn["Churn Rate"] = (
    tenure_churn["Churn"] * 100
)


fig = px.bar(
    tenure_churn,
    x="TenureGroup",
    y="Churn Rate",
    title="Churn Rate by Tenure Group",
    labels={
        "TenureGroup": "Tenure Group",
        "Churn Rate": "Churn Rate (%)"
    },
    text_auto=".1f"
)


st.plotly_chart(
    fig,
    use_container_width=True
)


# ============================================================
# CHURN BY SATISFACTION
# ============================================================

st.subheader(
    "Churn by Satisfaction Score"
)


satisfaction_churn = (
    analytics_df
    .groupby(
        "SatisfactionScore"
    )["Churn"]
    .mean()
    .reset_index()
)


satisfaction_churn["Churn Rate"] = (
    satisfaction_churn["Churn"] * 100
)


fig = px.bar(
    satisfaction_churn,
    x="SatisfactionScore",
    y="Churn Rate",
    title="Churn Rate by Satisfaction Score",
    labels={
        "SatisfactionScore": "Satisfaction Score",
        "Churn Rate": "Churn Rate (%)"
    },
    text_auto=".1f"
)


st.plotly_chart(
    fig,
    use_container_width=True
)


# ============================================================
# CHURN BY COMPLAINT
# ============================================================

st.subheader(
    "Churn by Customer Complaints"
)


complaint_churn = (
    analytics_df
    .groupby(
        "Complain"
    )["Churn"]
    .mean()
    .reset_index()
)


complaint_churn["Complaint Status"] = (
    complaint_churn["Complain"].map(
        {
            0: "No Complaint",
            1: "Complaint"
        }
    )
)


complaint_churn["Churn Rate"] = (
    complaint_churn["Churn"] * 100
)


fig = px.bar(
    complaint_churn,
    x="Complaint Status",
    y="Churn Rate",
    title="Churn Rate by Complaint Status",
    labels={
        "Complaint Status": "Complaint Status",
        "Churn Rate": "Churn Rate (%)"
    },
    text_auto=".1f"
)


st.plotly_chart(
    fig,
    use_container_width=True
)


# ============================================================
# CHURN BY ORDER CATEGORY
# ============================================================

st.subheader(
    "Churn by Preferred Order Category"
)


category_churn = (
    analytics_df
    .groupby(
        "PreferedOrderCat"
    )["Churn"]
    .mean()
    .reset_index()
)


category_churn["Churn Rate"] = (
    category_churn["Churn"] * 100
)


fig = px.bar(
    category_churn,
    x="PreferedOrderCat",
    y="Churn Rate",
    title="Churn Rate by Preferred Order Category",
    labels={
        "PreferedOrderCat": "Order Category",
        "Churn Rate": "Churn Rate (%)"
    },
    text_auto=".1f"
)


st.plotly_chart(
    fig,
    use_container_width=True
)


# ============================================================
# MODEL INFORMATION
# ============================================================

st.divider()

st.header(
    "📈 Model Information"
)


col1, col2, col3, col4 = st.columns(4)


with col1:

    st.write(
        "**Model:** Random Forest"
    )


with col2:

    st.write(
        f"**ROC-AUC:** {roc_auc:.3f}"
    )


with col3:

    st.write(
        f"**Test Customers:** {len(X_test):,}"
    )


with col4:

    st.write(
        "**Features:** "
        f"{X.shape[1]}"
    )


st.caption(
    "Random Forest was selected as the final model based "
    "on its overall predictive performance and ROC-AUC."
)