# Customer Churn Prediction & AI Retention Intelligence

An end-to-end machine learning and GenAI application that predicts customer churn, explains individual churn risk using SHAP, retrieves relevant customer-feedback evidence using RAG, and generates evidence-based customer retention recommendations through Google Gemini.

---

## 🚀 Project Overview

Customer churn is a major business problem where organizations need to identify customers who are likely to stop using their services.

This project builds an end-to-end customer churn intelligence system that combines:

- Machine Learning
- Explainable AI
- Generative AI
- Retrieval-Augmented Generation (RAG)
- Natural Language Processing
- Customer feedback analysis
- Interactive Streamlit visualization
- Automated testing

The system goes beyond simply predicting whether a customer will churn.

It explains **why the model considers a customer risky**, retrieves **similar customer-feedback evidence**, and uses an LLM to generate **business-oriented retention recommendations**.

---

## 🎯 Key Objectives

The project is designed to:

1. Predict customer churn probability.
2. Compare multiple machine learning classification models.
3. Select the best-performing model.
4. Explain individual churn predictions using SHAP.
5. Classify customers into different churn-risk levels.
6. Generate understandable AI explanations using Google Gemini.
7. Generate customer retention recommendations.
8. Retrieve semantically similar customer feedback using RAG.
9. Combine ML evidence and retrieved feedback using Gemini.
10. Provide an interactive Streamlit dashboard.
11. Validate important project components using automated tests.

---

# 🏗️ System Architecture

```text
                         Customer Dataset
                                │
                                ▼
                    Data Cleaning & EDA
                                │
                                ▼
                       Feature Engineering
                                │
                                ▼
                         Preprocessing
                                │
                                ▼
                  ┌─────────────────────────┐
                  │     ML Model Training   │
                  │                         │
                  │ Logistic Regression     │
                  │ Random Forest           │
                  │ Gradient Boosting       │
                  └────────────┬────────────┘
                               │
                               ▼
                       Model Comparison
                               │
                               ▼
                         Best Model
                       Random Forest
                               │
                               ▼
                      Churn Probability
                               │
                               ▼
                     SHAP Explainability
                               │
                               ▼
                      Customer Risk Level
                               │
                               ▼
                      Gemini AI Explanation
                               │
                               ▼
                   Retention Recommendation
                               │
                               ▼
                    RAG Feedback Retrieval
                               │
                               ▼
                  Similar Customer Feedback
                               │
                               ▼
                    Gemini RAG Intelligence
                               │
                               ▼
                     Streamlit Dashboard


📊 Dataset

The project uses an e-commerce customer churn dataset containing customer behavioral, satisfaction, demographic, and transaction-related information.

Dataset Features

The main dataset contains the following features:

Tenure
WarehouseToHome
NumberOfDeviceRegistered
PreferedOrderCat
SatisfactionScore
MaritalStatus
NumberOfAddress
Complain
DaySinceLastOrder
CashbackAmount
Churn

The original dataset contains approximately 3,941 customer records.

The Churn column is used as the target variable for classification.

🧹 Data Preprocessing

The preprocessing workflow includes:

Dataset inspection
Missing-value analysis
Duplicate detection
Duplicate removal
Numerical missing-value imputation
Categorical missing-value handling
Feature engineering
One-hot encoding
Train/test splitting
Feature Engineering

A new tenure-based categorical feature was created:

TenureGroup

The feature contains three categories:

Short
Medium
Long

The target variable is:

Churn
📈 Exploratory Data Analysis

Exploratory data analysis was performed to understand customer behavior and identify patterns related to churn.

The analysis includes:

Customer distribution analysis
Churn distribution
Numerical feature analysis
Categorical feature analysis
Customer satisfaction analysis
Complaint analysis
Tenure analysis
Order-related behavior
Cashback analysis

Visualization tools used in the project include:

Matplotlib
Seaborn
Plotly
⚖️ Handling Class Imbalance

Customer churn datasets can contain an imbalance between churned and non-churned customers.

To improve the model's ability to identify churn cases, class weighting was used for classification models such as:

Logistic Regression
Random Forest

This helps give greater importance to the minority churn class during model training.

🤖 Machine Learning Models

Three classification algorithms were evaluated.

1. Logistic Regression

Logistic Regression was used as the baseline classification model.

It provides a simple benchmark for evaluating customer churn prediction performance.

2. Random Forest

Random Forest was used as the main tree-based ensemble classification model.

It can capture nonlinear relationships between customer characteristics and churn behavior.

Random Forest was selected as the final model because it achieved the strongest overall performance among the evaluated models.

3. Gradient Boosting

Gradient Boosting was evaluated as another nonlinear machine learning model.

It builds an ensemble of sequential decision trees to improve classification performance.

🏆 Model Performance

The evaluated models achieved the following results:

Model	Accuracy	Precision	Recall	F1 Score	ROC-AUC
Random Forest	0.919	0.708	0.860	0.776	0.961
Gradient Boosting	0.914	0.768	0.682	0.723	0.948
Logistic Regression	0.784	0.426	0.916	0.582	0.925
Final Model

Random Forest was selected as the final churn prediction model.

The final model achieved:

Accuracy   : 0.919
Precision  : 0.708
Recall     : 0.860
F1 Score   : 0.776
ROC-AUC    : 0.961

The Random Forest model provides a strong balance between identifying churn customers and maintaining overall predictive performance.

🔍 Explainable AI with SHAP

The project uses SHAP (SHapley Additive exPlanations) to explain the predictions generated by the Random Forest model.

SHAP provides both global and individual customer-level explanations.

🌎 Global SHAP Explainability

Global SHAP analysis identifies features that have a strong influence on model predictions across the test dataset.

Important model indicators include:

Tenure
Complain
TenureGroup
NumberOfAddress
CashbackAmount
DaySinceLastOrder
PreferedOrderCat
WarehouseToHome
MaritalStatus
SatisfactionScore
👤 Individual Customer Explanation

The Streamlit application allows users to select an individual customer and examine the features contributing to the customer's predicted churn risk.

The system displays:

Customer churn probability
Customer risk level
Important SHAP features
Feature values
SHAP contribution values
Visual explanation of the prediction

This helps users understand why a particular customer is considered high or low risk instead of only seeing a prediction.

⚠️ SHAP Interpretation

SHAP values represent the contribution of features to the model prediction.

They should not be interpreted as proof that a feature causes customer churn.

The explanations describe model behavior rather than establishing causal relationships.

🚦 Customer Risk Classification

The predicted churn probability is converted into a business-oriented risk level.

Churn Probability >= 70%
        ↓
HIGH RISK
40% <= Churn Probability < 70%
        ↓
MEDIUM RISK
Churn Probability < 40%
        ↓
LOW RISK

This classification helps businesses prioritize customers for potential retention activities.

🧠 Google Gemini AI Integration

Google Gemini is integrated into the project to transform machine learning outputs into understandable business language.

The AI receives information such as:

Churn probability
Risk level
Important model indicators
SHAP-based customer information

Gemini generates:

Customer risk explanations
Business-oriented interpretations
Retention recommendations

The prompts are designed to:

Avoid unsupported causal claims
Avoid inventing customer information
Distinguish model evidence from retrieved evidence
Provide practical retention actions
Keep recommendations focused on the available evidence
💡 AI Retention Recommendations

The project converts churn predictions into actionable retention intelligence.

Instead of only displaying:

Customer churn probability: 82%

the system attempts to answer:

Why is the customer considered risky?

Which model indicators contribute to the prediction?

What actions could the business consider?

Gemini generates business-oriented retention recommendations based on the available model evidence.

📚 Retrieval-Augmented Generation (RAG)

The project includes a Retrieval-Augmented Generation pipeline to provide additional customer-feedback context.

The RAG system retrieves customer feedback that is semantically relevant to the selected customer's churn-risk profile.

🔎 RAG Architecture
Customer Risk Information
          │
          ▼
      Query Creation
          │
          ▼
    TF-IDF Vectorization
          │
          ▼
    Cosine Similarity
          │
          ▼
      Top-K Retrieval
          │
          ▼
Similar Customer Feedback
          │
          ▼
        Gemini
          │
          ▼
Evidence-Based Retention
Recommendation
🧮 RAG Retrieval Method

The current RAG implementation uses:

TF-IDF vectorization
Unigrams
Bigrams
Cosine similarity
Top-K retrieval

The feedback records are converted into TF-IDF vectors.

The customer's risk information is transformed into a retrieval query.

Cosine similarity is then used to identify the most relevant feedback records.

The top relevant records are passed to Gemini as supporting evidence.

💬 Customer Feedback Intelligence

The feedback corpus contains example customer experiences related to:

Customer complaints
Customer dissatisfaction
Customer service
Delivery problems
Delayed orders
Inactivity
Shopping experience
Cashback
Loyalty experience

The Streamlit application displays the retrieved information under:

📚 Similar Customer Feedback

Each retrieved feedback record includes:

Feedback Record ID
Feedback text
Similarity score
⚠️ RAG Data Limitation

The current feedback dataset is a demonstration corpus.

The retrieved feedback records are not necessarily the actual feedback belonging to the selected customer.

They represent similar customer experiences that may provide additional context for the retention analysis.

For a production system, the RAG component should be connected to real, appropriately governed and anonymized customer-feedback data.

🤖 Evidence-Based Retention Intelligence

The final AI layer combines machine learning evidence with retrieved customer-feedback evidence.

Churn Probability
        +
Risk Level
        +
SHAP Indicators
        +
Similar Customer Feedback
        │
        ▼
      Gemini
        │
        ▼
Evidence-Based
Retention Intelligence

The generated response contains:

Risk Summary

A concise explanation of the customer's predicted churn risk.

Evidence

The AI distinguishes between:

Machine learning/model evidence
Retrieved customer-feedback evidence
Recommended Actions

The system generates practical retention actions based on the available evidence.

Expected Business Goal

The recommendation describes the intended business objective, such as:

Reducing churn risk
Improving customer satisfaction
Resolving service issues
Improving customer engagement
🖥️ Streamlit Dashboard

The project provides an interactive Streamlit dashboard for exploring customer churn risk and retention intelligence.

The dashboard allows users to:

Select individual customers
View customer information
View churn probability
View churn risk level
Explore SHAP explanations
Generate AI explanations
Generate retention recommendations
Retrieve similar customer feedback
Generate RAG-based retention intelligence

Run the application using:

streamlit run app.py
🧪 Testing

The project includes automated testing using pytest.

The current automated test suite covers:

Data preprocessing
Machine learning model behavior
Explainability

Test files:

tests/
├── test_preprocessing.py
├── test_model.py
└── test_explainability.py

Run the complete test suite:

pytest -q

Current test result:

9 passed
🔎 RAG Testing

The project also includes dedicated tests for the RAG pipeline.

rag/
├── test_rag.py
└── test_full_rag.py
Test RAG Retrieval

Run:

python rag/test_rag.py

This verifies:

Feedback loading
TF-IDF vectorization
Similarity calculation
Top-K feedback retrieval
Test Complete RAG + Gemini Pipeline

Run:

python rag/test_full_rag.py

This verifies:

Customer risk input
RAG query creation
Feedback retrieval
Gemini recommendation generation
📁 Project Structure
customer-churn-prediction-main/
│
├── app.py
│
├── data_ecommerce_customer_churn.csv
│
├── requirements.txt
├── README.md
├── .gitignore
├── .env
│
├── rag/
│   ├── __init__.py
│   ├── customer_feedback.csv
│   ├── rag_engine.py
│   ├── test_rag.py
│   └── test_full_rag.py
│
├── risk/
│   └── action.ipynb
│
└── tests/
    ├── test_preprocessing.py
    ├── test_model.py
    └── test_explainability.py
⚙️ Installation
1. Clone the Repository
git clone <YOUR_GITHUB_REPOSITORY_URL>

Move into the project directory:

cd customer-churn-prediction-main
2. Create a Virtual Environment
python -m venv .venv

Activate the virtual environment on Ubuntu/Linux:

source .venv/bin/activate
3. Install Dependencies

Install the required Python packages:

pip install -r requirements.txt
🔐 Gemini API Configuration

The application uses Google Gemini for AI explanations and retention recommendations.

Create a .env file in the project root:

GEMINI_API_KEY=your_api_key_here

Never commit your API key to GitHub.

The project .gitignore excludes:

.env

This prevents the API key from being uploaded to the public repository.

▶️ Running the Application

Activate the virtual environment:

source .venv/bin/activate

Run the Streamlit application:

streamlit run app.py

Streamlit will display a local URL in the terminal.

Open that URL in your browser.

🧪 Running Tests

Run all automated tests:

pytest -q

Run the RAG retrieval test:

python rag/test_rag.py

Run the complete RAG + Gemini pipeline:

python rag/test_full_rag.py
🛡️ Limitations
1. Demonstration Feedback Corpus

The current RAG feedback dataset is a small demonstration corpus.

It is not directly connected to the selected customer's actual feedback history.

2. Predictive Modeling Is Not Causal Analysis

Machine learning predictions and SHAP values describe model behavior.

They do not prove that a particular customer characteristic causes churn.

3. LLM-Generated Recommendations

Gemini-generated recommendations are AI-generated suggestions.

They should be reviewed before being used for real-world business decisions.

4. Dataset Generalization

Model performance depends on the dataset used for training and evaluation.

Performance may differ when the model is applied to another customer population or business environment.

5. Production Data Requirements

A production implementation should use:

Secure customer data
Anonymized information
Appropriate access controls
Data governance
Model monitoring
Validation procedures
🔮 Future Improvements

Potential improvements include:

Integration with real customer-feedback data
Production vector database
Sentence-transformer embeddings
Improved semantic retrieval
Retrieval evaluation metrics
Model calibration
Cross-validation
Hyperparameter optimization
Production preprocessing pipelines
Model monitoring
Data drift detection
Retention campaign tracking
A/B testing of retention strategies
Role-based dashboard access
Cloud deployment
Production logging
Application monitoring
🧰 Technologies Used
Programming
Python
Data Processing
Pandas
NumPy
Machine Learning
Scikit-learn
Explainable AI
SHAP
Visualization
Matplotlib
Seaborn
Plotly
Generative AI
Google Gemini
google-genai
RAG / NLP
TF-IDF
Cosine Similarity
Application
Streamlit
Testing
pytest
Configuration
python-dotenv
📌 Key Results
Machine Learning

The final Random Forest model achieved:

Accuracy   : 0.919
Precision  : 0.708
Recall     : 0.860
F1 Score   : 0.776
ROC-AUC    : 0.961
Explainable AI

SHAP provides customer-level explanations of Random Forest churn predictions.

Generative AI

Google Gemini converts model outputs into understandable business explanations and retention recommendations.

RAG

The RAG pipeline retrieves similar customer-feedback evidence and provides additional context for AI-generated retention recommendations.

Streamlit

The complete system is available through an interactive Streamlit dashboard.

Testing

The current automated test suite reports:

9 passed
💼 Business Value

The project demonstrates how predictive analytics can be transformed into actionable customer-retention intelligence.

A traditional churn model might only provide:

Customer Churn Probability: 82%

This project goes further by providing:

Why is the customer considered high risk?

Which model indicators contribute to the prediction?

What similar customer experiences are relevant?

What retention actions could the business consider?

The system creates a bridge between:

Machine Learning
       ↓
Explainable AI
       ↓
Generative AI
       ↓
Retrieval-Augmented Generation
       ↓
Business Decision Support
🎓 Project Learning Outcomes

This project demonstrates practical implementation of:

Data preprocessing
Exploratory data analysis
Feature engineering
Classification
Imbalanced classification
Model comparison
Model evaluation
Random Forest
Gradient Boosting
Logistic Regression
SHAP explainability
NLP
TF-IDF
Cosine similarity
Retrieval-Augmented Generation
Google Gemini
Prompt engineering
Streamlit application development
Automated testing
AI-assisted business recommendations
👨‍💻 Project Skills Demonstrated

This project demonstrates practical experience in:

Data Analytics
Machine Learning
Explainable AI
Generative AI
Natural Language Processing
Retrieval-Augmented Generation
Business Intelligence
Python Development
Streamlit Development
Model Evaluation
Automated Testing
📜 Project Disclaimer

This project is intended for educational, portfolio and demonstration purposes.

The churn predictions and AI-generated recommendations should not be treated as guaranteed outcomes or as proof of customer behavior.

Production use would require additional validation, monitoring, security, data governance, model evaluation and business testing.

⭐ Project Summary

This project demonstrates an end-to-end approach to customer churn analysis by combining predictive machine learning with explainable AI, generative AI and retrieval-augmented generation.

The system does not stop at predicting churn.

It connects:

Prediction
    ↓
Explanation
    ↓
Evidence
    ↓
Recommendation
    ↓
Business Action

The final application provides a practical foundation for building AI-powered customer retention and decision-support systems.


This is the **complete single README file** in the exact format you requested.