from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from preprocessing import load_data
from exploration import explore_data
from traditional_models import run_traditional_models
from training import run_neural_networks
from evaluation import export_results


# Project paths
BASE_PATH = Path(__file__).resolve().parent

DATA_PATH = BASE_PATH / "data" / "Bank_Personal_Loan_Modelling.csv"

RESULTS_PATH = BASE_PATH / "results" / "demo"

MODELS_PATH = BASE_PATH / "models" / "demo"

SEED = 42


def main():

    print("=" * 60)
    print("BANK PERSONAL LOAN CLASSIFICATION")
    print("=" * 60)

    # Create output directories
    RESULTS_PATH.mkdir(parents=True, exist_ok=True)
    MODELS_PATH.mkdir(parents=True, exist_ok=True)

    # Load dataset
    print("\nLoading dataset...")

    data = load_data(DATA_PATH)

    print("Dataset loaded successfully.")
    print("Dataset shape:", data.shape)

    # Part 1 - Dataset exploration
    explore_data(
        data,
        RESULTS_PATH
    )

    # Parts 2 and 3 - Traditional machine learning
    traditional_results = run_traditional_models(
        data,
        seed=SEED
    )

    # Part 4 - Neural networks
    nn_results = run_neural_networks(
        data,
        seed=SEED
    )

    # Evaluation and results export
    all_results = export_results(
        traditional_results,
        nn_results,
        RESULTS_PATH,
        MODELS_PATH
    )

    print("\n" + "=" * 60)
    print("DEMONSTRATION COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print("\nTotal models evaluated:", len(all_results))

    print("\nHighest test F1-score:")
    print(all_results.iloc[0].to_string())

    print("\nResults saved to:", RESULTS_PATH)
    print("Models saved to:", MODELS_PATH)


if __name__ == "__main__":

    main()