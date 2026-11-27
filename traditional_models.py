import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score

from preprocessing import select_features
from preprocessing import split_data
from preprocessing import fit_preprocessor
from preprocessing import transform_data
from preprocessing import oversample_data


def train_and_evaluate(
    model, model_name, X_train, y_train, X_test, y_test
):

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    results = {
        "Model": model_name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1-score": f1_score(
            y_test, predictions, zero_division=0
        )
    }

    print(f"\n{model_name}")

    for metric, value in results.items():

        if metric != "Model":
            print(f"{metric}: {value:.4f}")

    return results


def run_traditional_models(data, seed=42):

    print("\n=== Parts 2 and 3: Traditional Models ===")

    # Feature selection
    X, y = select_features(data)

    # Dataset splitting
    X_train, X_test, y_train, y_test = split_data(
        X, y, seed=seed
    )

    print("\nOriginal training dataset:", X_train.shape)
    print("Testing dataset:", X_test.shape)

    # Data transformation
    X_train_encoded, scaler, feature_columns = fit_preprocessor(
        X_train
    )

    X_test_encoded = transform_data(
        X_test, scaler, feature_columns
    )

    # Random oversampling
    X_train_balanced, y_train_balanced = oversample_data(
        X_train_encoded, y_train, seed=seed
    )

    print("\nTransformed training dataset:", X_train_encoded.shape)
    print("Balanced training dataset:", X_train_balanced.shape)

    print("\nOriginal class distribution:")
    print(y_train.value_counts())

    print("\nBalanced class distribution:")
    print(y_train_balanced.value_counts())

    results = []

    # Logistic Regression - Baseline
    results.append(
        train_and_evaluate(
            LogisticRegression(max_iter=10000),
            "LR - Baseline",
            X_train,
            y_train,
            X_test,
            y_test
        )
    )

    # Logistic Regression - Transformed
    results.append(
        train_and_evaluate(
            LogisticRegression(max_iter=10000),
            "LR - Transformed",
            X_train_encoded,
            y_train,
            X_test_encoded,
            y_test
        )
    )

    # Logistic Regression - Oversampled
    results.append(
        train_and_evaluate(
            LogisticRegression(max_iter=10000),
            "LR - Oversampled",
            X_train_balanced,
            y_train_balanced,
            X_test_encoded,
            y_test
        )
    )

    # Decision Tree - Baseline
    results.append(
        train_and_evaluate(
            DecisionTreeClassifier(random_state=seed),
            "DT - Baseline",
            X_train,
            y_train,
            X_test,
            y_test
        )
    )

    # Decision Tree - Transformed
    results.append(
        train_and_evaluate(
            DecisionTreeClassifier(random_state=seed),
            "DT - Transformed",
            X_train_encoded,
            y_train,
            X_test_encoded,
            y_test
        )
    )

    # Decision Tree - Oversampled
    results.append(
        train_and_evaluate(
            DecisionTreeClassifier(random_state=seed),
            "DT - Oversampled",
            X_train_balanced,
            y_train_balanced,
            X_test_encoded,
            y_test
        )
    )

    results = pd.DataFrame(results)

    print("\nTraditional model results:")
    print(results.to_string(index=False))

    return results