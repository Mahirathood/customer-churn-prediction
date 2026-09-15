import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score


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


def test_model_training():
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

    assert hasattr(model, "predict")
    assert hasattr(model, "predict_proba")


def test_model_predictions():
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

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    assert len(predictions) == len(y_test)
    assert len(probabilities) == len(y_test)

    assert set(predictions).issubset({0, 1})
    assert ((probabilities >= 0) & (probabilities <= 1)).all()


def test_model_roc_auc():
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

    probabilities = model.predict_proba(X_test)[:, 1]

    auc = roc_auc_score(y_test, probabilities)

    assert 0.5 <= auc <= 1.0