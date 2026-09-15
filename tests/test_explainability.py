import pandas as pd
import shap
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier


DATA_PATH = "data_ecommerce_customer_churn.csv"


def prepare_data():
    df = pd.read_csv(DATA_PATH)

    df["TenureGroup"] = pd.cut(
        df["Tenure"],
        bins=[-1, 6, 24, df["Tenure"].max()],
        labels=["Short", "Medium", "Long"]
    )

    df = df.drop_duplicates().copy()

    numerical_columns = [
        "Tenure",
        "WarehouseToHome",
        "NumberOfDeviceRegistered",
        "SatisfactionScore",
        "NumberOfAddress",
        "Complain",
        "DaySinceLastOrder",
        "CashbackAmount",
    ]

    categorical_columns = [
        "PreferedOrderCat",
        "MaritalStatus",
        "TenureGroup",
    ]

    for column in numerical_columns:
        df[column] = df[column].fillna(df[column].median())

    for column in categorical_columns:
        df[column] = df[column].astype("object")
        df[column] = df[column].fillna("Unknown")

    df_encoded = pd.get_dummies(df, drop_first=True)

    X = df_encoded.drop("Churn", axis=1)
    y = df_encoded["Churn"]

    return X, y


def test_shap_explainer():
    X, y = prepare_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    model = RandomForestClassifier(
        n_estimators=50,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    explainer = shap.TreeExplainer(model)

    shap_values = explainer.shap_values(X_test)

    assert shap_values is not None


def test_shap_feature_count():
    X, y = prepare_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    model = RandomForestClassifier(
        n_estimators=50,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    explainer = shap.TreeExplainer(model)

    shap_values = explainer.shap_values(X_test)

    if isinstance(shap_values, list):
        shap_array = shap_values[1]
    else:
        shap_array = shap_values[:, :, 1]

    assert shap_array.shape[0] == X_test.shape[0]
    assert shap_array.shape[1] == X_test.shape[1]


def test_retention_priority_logic():
    def get_retention_priority(churn_probability):
        if churn_probability >= 0.70:
            return "High"
        elif churn_probability >= 0.40:
            return "Medium"
        else:
            return "Low"

    assert get_retention_priority(0.80) == "High"
    assert get_retention_priority(0.50) == "Medium"
    assert get_retention_priority(0.20) == "Low"