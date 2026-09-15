import pandas as pd


DATA_PATH = "data_ecommerce_customer_churn.csv"


def test_dataset_loads():
    df = pd.read_csv(DATA_PATH)

    assert not df.empty
    assert df.shape[0] > 0
    assert df.shape[1] > 0


def test_required_columns_exist():
    df = pd.read_csv(DATA_PATH)

    required_columns = [
        "Tenure",
        "WarehouseToHome",
        "NumberOfDeviceRegistered",
        "PreferedOrderCat",
        "SatisfactionScore",
        "MaritalStatus",
        "NumberOfAddress",
        "Complain",
        "DaySinceLastOrder",
        "CashbackAmount",
        "Churn",
    ]

    for column in required_columns:
        assert column in df.columns


def test_churn_values_are_valid():
    df = pd.read_csv(DATA_PATH)

    assert set(df["Churn"].dropna().unique()).issubset({0, 1})