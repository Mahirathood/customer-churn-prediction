from rag.rag_engine import run_rag


def main():
    print("=" * 70)
    print("CUSTOMER RETENTION RAG INTELLIGENCE")
    print("=" * 70)

    customer_probability = 0.87
    priority = "High"

    shap_factors = [
        ("Complain", "Yes"),
        ("SatisfactionScore", "Low"),
        ("DaySinceLastOrder", "High"),
        ("NumberOfAddress", "Multiple"),
        ("CashbackAmount", "Moderate")
    ]

    query = """
    Customer is at high churn risk.
    Customer has complained about the service,
    has low satisfaction and has not ordered recently.
    """

    print("\nRunning RAG pipeline...")

    result = run_rag(
        customer_probability=customer_probability,
        priority=priority,
        shap_factors=shap_factors,
        query=query,
        top_k=3
    )

    print("\nRETRIEVED CUSTOMER EVIDENCE")
    print("-" * 70)

    for item in result["retrieved_feedback"]:
        print(f"\nCustomer ID: {item['CustomerID']}")
        print(f"Similarity: {item['Similarity']:.2f}")
        print(f"Feedback: {item['Feedback']}")

    print("\n\nAI RETENTION RECOMMENDATION")
    print("-" * 70)
    print(result["recommendation"])

    print("\n" + "=" * 70)
    print("RAG PIPELINE COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
