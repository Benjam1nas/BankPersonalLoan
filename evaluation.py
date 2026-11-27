import os
import joblib
import pandas as pd
import torch
import matplotlib.pyplot as plt

from sklearn.metrics import ConfusionMatrixDisplay

from preprocessing import NUMERICAL_COLUMNS


# Classification metrics
METRICS = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-score"
]


# File names for neural network experiments
MODEL_NAMES = {
    "Baseline NN": "baseline",
    "Experiment 1": "experiment1",
    "Experiment 2": "experiment2"
}


# Training and validation loss visualization
def plot_losses(history, model_name, plots_path):

    plt.figure(figsize=(12, 8))

    plt.plot(
        history["Epoch"],
        history["Train Loss"],
        label="Training loss"
    )

    plt.plot(
        history["Epoch"],
        history["Validation Loss"],
        label="Validation loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"{model_name} - Training and Validation Loss")

    plt.legend()
    plt.grid()
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            plots_path,
            f"{MODEL_NAMES[model_name]}_loss.png"
        )
    )

    plt.close()


# Validation classification metrics visualization
def plot_metrics(history, model_name, plots_path):

    plt.figure(figsize=(12, 8))

    for metric in METRICS:

        plt.plot(
            history["Epoch"],
            history[f"Validation {metric}"],
            label=metric
        )

    plt.xlabel("Epoch")
    plt.ylabel("Score")
    plt.title(f"{model_name} - Validation Metrics")

    plt.legend()
    plt.grid()
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            plots_path,
            f"{MODEL_NAMES[model_name]}_metrics.png"
        )
    )

    plt.close()


# Obtain neural network predictions
def get_predictions(model, loader, device):

    model.eval()

    all_predictions = []
    all_targets = []

    with torch.no_grad():

        for features, targets in loader:

            features = features.to(device)

            outputs = model(features)

            probabilities = torch.sigmoid(outputs)

            predictions = (probabilities >= 0.5).int()

            all_predictions.extend(
                predictions.cpu().numpy().flatten()
            )

            all_targets.extend(
                targets.cpu().numpy().flatten()
            )

    return all_targets, all_predictions


# Confusion matrix visualization
def plot_confusion_matrix(
    model, model_name, loader, device, plots_path
):

    targets, predictions = get_predictions(
        model,
        loader,
        device
    )

    fig, ax = plt.subplots(figsize=(8, 8))

    ConfusionMatrixDisplay.from_predictions(
        targets,
        predictions,
        labels=[0, 1],
        display_labels=[0, 1],
        cmap="Blues",
        ax=ax
    )

    plt.title(f"{model_name} - Test Confusion Matrix")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            plots_path,
            f"{MODEL_NAMES[model_name]}_confusion_matrix.png"
        )
    )

    plt.close()


# Classification model comparison
def plot_comparison(results, title, file_name, plots_path):

    results.set_index("Model")[METRICS].plot(
        kind="bar",
        figsize=(16, 8)
    )

    plt.title(title)
    plt.ylabel("Score")
    plt.xlabel("Model")

    plt.ylim(0, 1.05)
    plt.xticks(rotation=45, ha="right")

    plt.legend()
    plt.grid(axis="y")
    plt.tight_layout()

    plt.savefig(
        os.path.join(plots_path, file_name)
    )

    plt.close()


# Export trained neural networks
def save_models(nn_results, models_path):

    os.makedirs(models_path, exist_ok=True)

    for model_name, model in nn_results["models"].items():

        file_name = f"{MODEL_NAMES[model_name]}_nn.pth"

        torch.save(
            model.state_dict(),
            os.path.join(models_path, file_name)
        )

    # Save preprocessing parameters
    joblib.dump(
        {
            "scaler": nn_results["scaler"],
            "numerical_columns": NUMERICAL_COLUMNS,
            "feature_columns": nn_results["feature_columns"]
        },
        os.path.join(models_path, "preprocessing.pkl")
    )

    print("\nNeural network models saved successfully.")


# Generate and export all experimental results
def export_results(
    traditional_results,
    nn_results,
    results_path,
    models_path
):

    print("\n=== Model Evaluation and Results Export ===")

    os.makedirs(results_path, exist_ok=True)

    plots_path = os.path.join(results_path, "plots")

    os.makedirs(plots_path, exist_ok=True)

    validation_results = nn_results["validation_results"]
    test_results = nn_results["test_results"]

    histories = nn_results["histories"]
    models = nn_results["models"]

    test_loader = nn_results["test_loader"]
    device = nn_results["device"]

    # Export training histories and plots
    for model_name, history in histories.items():

        history.to_csv(
            os.path.join(
                results_path,
                f"{MODEL_NAMES[model_name]}_history.csv"
            ),
            index=False
        )

        plot_losses(
            history,
            model_name,
            plots_path
        )

        plot_metrics(
            history,
            model_name,
            plots_path
        )

    # Export confusion matrices
    for model_name, model in models.items():

        plot_confusion_matrix(
            model,
            model_name,
            test_loader,
            device,
            plots_path
        )

    # Export traditional model results
    traditional_results.to_csv(
        os.path.join(
            results_path,
            "traditional_results.csv"
        ),
        index=False
    )

    # Export neural network validation results
    validation_results.to_csv(
        os.path.join(
            results_path,
            "validation_results.csv"
        ),
        index=False
    )

    # Export neural network testing results
    test_results.to_csv(
        os.path.join(
            results_path,
            "test_results.csv"
        ),
        index=False
    )

    # Combine traditional and neural network results
    all_results = pd.concat(
        [
            traditional_results,
            test_results.drop(columns=["Loss"])
        ],
        ignore_index=True
    )

    all_results = all_results.sort_values(
        by="F1-score",
        ascending=False
    ).reset_index(drop=True)

    all_results.to_csv(
        os.path.join(
            results_path,
            "all_model_results.csv"
        ),
        index=False
    )

    # Validation performance comparison
    plot_comparison(
        validation_results,
        "Neural Network Validation Performance",
        "validation_comparison.png",
        plots_path
    )

    # Testing performance comparison
    plot_comparison(
        test_results,
        "Neural Network Testing Performance",
        "test_comparison.png",
        plots_path
    )

    # Traditional model comparison
    plot_comparison(
        traditional_results,
        "Traditional Machine Learning Performance",
        "traditional_comparison.png",
        plots_path
    )

    # Overall model comparison
    plot_comparison(
        all_results,
        "Comparison of All Classification Models",
        "all_model_comparison.png",
        plots_path
    )

    # Export trained models and preprocessing parameters
    save_models(
        nn_results,
        models_path
    )

    # Display final model comparison
    print("\n=== Final Model Comparison ===")

    print(all_results.to_string(index=False))

    print("\nModelling results exported successfully.")
    print("Results directory:", results_path)
    print("Plots directory:", plots_path)
    print("Models directory:", models_path)

    return all_results