import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample


# Numerical features selected for standardization
NUMERICAL_COLUMNS = [
    "Age",
    "Experience",
    "Income",
    "CCAvg",
    "Mortgage"
]


def load_data(data_path):

    data = pd.read_csv(data_path)

    data["CCAvg"] = data["CCAvg"].astype(str).str.replace(
        "/", ".", regex=False
    )

    data["CCAvg"] = pd.to_numeric(
        data["CCAvg"], errors="coerce"
    )

    return data


def clean_data(data):

    data = data.copy()

    data.loc[data["Experience"] < 0, "Experience"] = 0

    return data


def select_features(data):

    X = data.drop(
        columns=["ID", "ZIP Code", "Personal Loan"]
    )

    y = data["Personal Loan"]

    return X, y


def split_data(X, y, seed=42, validation=False):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=seed,
        stratify=y
    )

    if validation:

        X_train, X_val, y_train, y_val = train_test_split(
            X_train,
            y_train,
            test_size=0.2,
            random_state=seed,
            stratify=y_train
        )

        return X_train, X_val, X_test, y_train, y_val, y_test

    return X_train, X_test, y_train, y_test


def fit_preprocessor(X_train):

    X_train = X_train.copy()

    X_train.loc[X_train["Experience"] < 0, "Experience"] = 0

    scaler = StandardScaler()

    X_train[NUMERICAL_COLUMNS] = scaler.fit_transform(
        X_train[NUMERICAL_COLUMNS]
    )

    X_train = pd.get_dummies(
        X_train,
        columns=["Education"],
        dtype=int
    )

    feature_columns = X_train.columns.tolist()

    return X_train, scaler, feature_columns


def transform_data(X, scaler, feature_columns):

    X = X.copy()

    X.loc[X["Experience"] < 0, "Experience"] = 0

    X[NUMERICAL_COLUMNS] = scaler.transform(
        X[NUMERICAL_COLUMNS]
    )

    X = pd.get_dummies(
        X,
        columns=["Education"],
        dtype=int
    )

    X = X.reindex(
        columns=feature_columns,
        fill_value=0
    )

    return X


def oversample_data(X_train, y_train, seed=42):

    train_data = X_train.copy()

    train_data["Personal Loan"] = y_train

    majority = train_data[
        train_data["Personal Loan"] == 0
    ]

    minority = train_data[
        train_data["Personal Loan"] == 1
    ]

    minority_oversampled = resample(
        minority,
        replace=True,
        n_samples=len(majority),
        random_state=seed
    )

    train_balanced = pd.concat([
        majority,
        minority_oversampled
    ])

    train_balanced = train_balanced.sample(
        frac=1,
        random_state=seed
    )

    X_train_balanced = train_balanced.drop(
        columns=["Personal Loan"]
    )

    y_train_balanced = train_balanced["Personal Loan"]

    return X_train_balanced, y_train_balanced