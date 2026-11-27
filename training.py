import copy
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import TensorDataset, DataLoader

from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score

from preprocessing import select_features
from preprocessing import split_data
from preprocessing import fit_preprocessor
from preprocessing import transform_data
from preprocessing import oversample_data

from neural_networks import BaselineNN
from neural_networks import ComplexNN
from neural_networks import count_parameters


# Training hyperparameters
SEED = 42
EPOCHS = 50
BATCH_SIZE = 32
LEARNING_RATE = 0.001


# Device selection
def get_device():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nUsing device:", device)
    print("PyTorch version:", torch.__version__)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    return device


# Random seed initialization
def set_seed(seed):

    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# Tensor and DataLoader creation
def create_loader(X, y, shuffle=False):

    X_tensor = torch.tensor(
        X.to_numpy(),
        dtype=torch.float32
    )

    y_tensor = torch.tensor(
        y.to_numpy(),
        dtype=torch.float32
    ).reshape(-1, 1)

    dataset = TensorDataset(X_tensor, y_tensor)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle
    )

    return loader


# Model evaluation
def evaluate_model(model, loader, criterion, device):

    model.eval()

    total_loss = 0.0

    all_predictions = []
    all_targets = []

    with torch.no_grad():

        for features, targets in loader:

            features = features.to(device)
            targets = targets.to(device)

            outputs = model(features)

            loss = criterion(outputs, targets)

            total_loss += loss.item() * features.size(0)

            probabilities = torch.sigmoid(outputs)

            predictions = (probabilities >= 0.5).int()

            all_predictions.extend(
                predictions.cpu().numpy().flatten()
            )

            all_targets.extend(
                targets.cpu().numpy().flatten()
            )

    return {
        "Loss": total_loss / len(loader.dataset),

        "Accuracy": accuracy_score(
            all_targets, all_predictions
        ),

        "Precision": precision_score(
            all_targets, all_predictions, zero_division=0
        ),

        "Recall": recall_score(
            all_targets, all_predictions, zero_division=0
        ),

        "F1-score": f1_score(
            all_targets, all_predictions, zero_division=0
        )
    }


# Neural network training loop
def train_model(model, train_loader, val_loader, device):

    criterion = nn.BCEWithLogitsLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    history = []

    best_f1 = -1.0
    best_model_state = None
    best_epoch = 0

    start_time = time.time()

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0.0

        for features, targets in train_loader:

            features = features.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()

            outputs = model(features)

            loss = criterion(outputs, targets)

            loss.backward()

            optimizer.step()

            total_loss += loss.item() * features.size(0)

        train_loss = total_loss / len(train_loader.dataset)

        val_metrics = evaluate_model(
            model,
            val_loader,
            criterion,
            device
        )

        history.append({
            "Epoch": epoch + 1,
            "Train Loss": train_loss,
            "Validation Loss": val_metrics["Loss"],
            "Validation Accuracy": val_metrics["Accuracy"],
            "Validation Precision": val_metrics["Precision"],
            "Validation Recall": val_metrics["Recall"],
            "Validation F1-score": val_metrics["F1-score"]
        })

        # Save the best model checkpoint
        if val_metrics["F1-score"] > best_f1:

            best_f1 = val_metrics["F1-score"]

            best_epoch = epoch + 1

            best_model_state = copy.deepcopy(
                model.state_dict()
            )

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_metrics['Loss']:.4f} | "
            f"Val Accuracy: {val_metrics['Accuracy']:.4f} | "
            f"Val F1: {val_metrics['F1-score']:.4f}"
        )

    # Restore the best model checkpoint
    model.load_state_dict(best_model_state)

    training_time = time.time() - start_time

    print(f"\nTraining time: {training_time:.2f} seconds")
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation F1-score: {best_f1:.4f}")

    return pd.DataFrame(history), training_time, best_epoch


# Execute all neural network experiments
def run_neural_networks(data, seed=SEED):

    print("\n=== Part 4: Neural Networks ===")

    set_seed(seed)

    device = get_device()

    criterion = nn.BCEWithLogitsLoss()

    # Feature selection
    X, y = select_features(data)

    # Dataset splitting
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(
        X, y, seed=seed, validation=True
    )

    # Data transformation
    X_train_encoded, scaler, feature_columns = fit_preprocessor(
        X_train
    )

    X_val_encoded = transform_data(
        X_val, scaler, feature_columns
    )

    X_test_encoded = transform_data(
        X_test, scaler, feature_columns
    )

    # Random oversampling
    X_train_balanced, y_train_balanced = oversample_data(
        X_train_encoded, y_train, seed=seed
    )

    print("\nOriginal training dataset:", X_train_encoded.shape)
    print("Balanced training dataset:", X_train_balanced.shape)
    print("Validation dataset:", X_val_encoded.shape)
    print("Testing dataset:", X_test_encoded.shape)

    # DataLoader creation
    train_loader = create_loader(
        X_train_encoded, y_train, shuffle=True
    )

    train_balanced_loader = create_loader(
        X_train_balanced, y_train_balanced, shuffle=True
    )

    val_loader = create_loader(
        X_val_encoded, y_val
    )

    test_loader = create_loader(
        X_test_encoded, y_test
    )

    input_size = X_train_encoded.shape[1]

    # Experiment configurations
    experiments = [
        ("Baseline NN", BaselineNN, train_loader),
        ("Experiment 1", BaselineNN, train_balanced_loader),
        ("Experiment 2", ComplexNN, train_balanced_loader)
    ]

    validation_results = []
    test_results = []

    histories = {}
    models = {}

    # Train all neural networks
    for model_name, architecture, loader in experiments:

        print(f"\n=== Training {model_name} ===")

        set_seed(seed)

        model = architecture(input_size).to(device)

        parameters = count_parameters(model)

        print("Trainable parameters:", parameters)

        history, training_time, best_epoch = train_model(
            model,
            loader,
            val_loader,
            device
        )

        # Validation evaluation
        val_metrics = evaluate_model(
            model,
            val_loader,
            criterion,
            device
        )

        validation_results.append({
            "Model": model_name,
            "Parameters": parameters,
            **val_metrics,
            "Training Time (s)": training_time,
            "Best Epoch": best_epoch
        })

        histories[model_name] = history

        models[model_name] = model

    # Final testing dataset evaluation
    for model_name, model in models.items():

        test_metrics = evaluate_model(
            model,
            test_loader,
            criterion,
            device
        )

        test_results.append({
            "Model": model_name,
            **test_metrics
        })

    # Convert results into DataFrames
    validation_results = pd.DataFrame(validation_results)
    test_results = pd.DataFrame(test_results)

    print("\nNeural network validation results:")
    print(validation_results.to_string(index=False))

    print("\nNeural network testing results:")
    print(test_results.to_string(index=False))

    # Return results for visualization and export
    return {
        "validation_results": validation_results,
        "test_results": test_results,
        "histories": histories,
        "models": models,
        "scaler": scaler,
        "feature_columns": feature_columns,
        "test_loader": test_loader,
        "device": device
    }