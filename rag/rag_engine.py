import os
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from dotenv import load_dotenv
from google import genai


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

FEEDBACK_PATH = os.path.join(
    BASE_DIR,
    "rag",
    "customer_feedback.csv"
)


# ---------------------------------------------------------
# Load customer feedback
# ---------------------------------------------------------

def load_feedback():

    df = pd.read_csv(FEEDBACK_PATH)

    if "Feedback" not in df.columns:
        raise ValueError(
            "customer_feedback.csv must contain a 'Feedback' column."
        )

    df["Feedback"] = (
        df["Feedback"]
        .fillna("")
        .astype(str)
    )

    return df


# ---------------------------------------------------------
# Build TF-IDF retriever
# ---------------------------------------------------------

def build_retriever(df):

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2)
    )

    feedback_vectors = vectorizer.fit_transform(
        df["Feedback"]
    )

    return vectorizer, feedback_vectors


# ---------------------------------------------------------
# Retrieve relevant feedback
# ---------------------------------------------------------

def retrieve_feedback(
    query,
    df,
    vectorizer,
    feedback_vectors,
    top_k=3
):

    query_vector = vectorizer.transform([query])

    similarity_scores = cosine_similarity(
        query_vector,
        feedback_vectors
    ).flatten()

    top_indices = (
        similarity_scores
        .argsort()[-top_k:][::-1]
    )

    results = []

    for index in top_indices:

        results.append({
            "CustomerID": int(
                df.iloc[index]["CustomerID"]
            ),
            "Feedback": df.iloc[index]["Feedback"],
            "Similarity": float(
                similarity_scores[index]
            )
        })

    return results


# ---------------------------------------------------------
# Format retrieved evidence
# ---------------------------------------------------------

def format_feedback(results):

    if not results:
        return "No relevant customer feedback found."

    evidence = []

    for i, result in enumerate(
        results,
        start=1
    ):

        evidence.append(
            f"{i}. {result['Feedback']} "
            f"(similarity: {result['Similarity']:.2f})"
        )

    return "\n".join(evidence)


# ---------------------------------------------------------
# Gemini retention recommendation
# ---------------------------------------------------------

def generate_retention_recommendation(
    customer_probability,
    priority,
    shap_factors,
    retrieved_feedback
):

    load_dotenv()

    api_key = os.getenv(
        "GEMINI_API_KEY"
    )

    if not api_key:

        return (
            "Gemini API key not found. "
            "Please configure GEMINI_API_KEY "
            "in your .env file."
        )

    client = genai.Client(
        api_key=api_key
    )

    feedback_text = format_feedback(
        retrieved_feedback
    )

    shap_text = "\n".join(
        [
            f"- {feature}: {value}"
            for feature, value in shap_factors
        ]
    )

    prompt = f"""
You are a customer retention intelligence assistant.

Analyze the following customer information.

CHURN PROBABILITY:
{customer_probability:.2%}

RETENTION PRIORITY:
{priority}

TOP MODEL FACTORS:
{shap_text}

RELEVANT CUSTOMER FEEDBACK:
{feedback_text}

Provide an evidence-based retention recommendation.

Requirements:

1. Explain the customer's risk in simple business language.
2. Connect the model factors with the retrieved feedback.
3. Recommend 2 to 4 specific retention actions.
4. Do not claim correlation proves causation.
5. Do not invent information.
6. Clearly distinguish model evidence from customer feedback.
7. Keep the response concise and useful.

Format:

Risk Summary:
...

Evidence:
...

Recommended Actions:
1. ...
2. ...
3. ...

Expected Business Goal:
...
"""

    try:

        response = client.models.generate_content(
            model="gemini-3.5-flash",
            contents=prompt
        )

        return response.text

    except Exception as e:

        return (
            f"Gemini recommendation failed: {str(e)}"
        )


# ---------------------------------------------------------
# Complete RAG pipeline
# ---------------------------------------------------------

def run_rag(
    customer_probability,
    priority,
    shap_factors,
    query,
    top_k=3
):

    df = load_feedback()

    vectorizer, feedback_vectors = (
        build_retriever(df)
    )

    retrieved_feedback = retrieve_feedback(
        query=query,
        df=df,
        vectorizer=vectorizer,
        feedback_vectors=feedback_vectors,
        top_k=top_k
    )

    recommendation = (
        generate_retention_recommendation(
            customer_probability=customer_probability,
            priority=priority,
            shap_factors=shap_factors,
            retrieved_feedback=retrieved_feedback
        )
    )

    return {
        "retrieved_feedback": retrieved_feedback,
        "recommendation": recommendation
    }