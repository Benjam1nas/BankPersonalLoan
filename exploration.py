import os
import pandas as pd
import matplotlib.pyplot as plt


def explore_data(data, results_path):

    print("\n=== Part 1: Dataset Exploration ===")

    plots_path = os.path.join(results_path, "exploration")
    os.makedirs(plots_path, exist_ok=True)

    # Dataset dimensions and structure
    print("\nDataset shape:")
    print(data.shape)

    print("\nDataset columns:")
    print(data.columns.tolist())

    print("\nData types:")
    print(data.dtypes)

    # Data quality
    print("\nMissing values:")
    print(data.isna().sum())

    print("\nDuplicate records:")
    print(data.duplicated().sum())

    print("\nNegative experience values:")
    print((data["Experience"] < 0).sum())

    # Target distribution
    print("\nTarget class distribution:")
    print(data["Personal Loan"].value_counts())

    # Descriptive statistics
    statistics = data[["Age", "Income", "CCAvg"]].describe()

    print("\nDescriptive statistics:")
    print(statistics)

    statistics.to_csv(
        os.path.join(plots_path, "statistics.csv")
    )

    # Correlation analysis
    correlations = data[
        ["Income", "CCAvg", "Mortgage", "Personal Loan"]
    ].corr()

    print("\nCorrelations:")
    print(correlations)

    correlations.to_csv(
        os.path.join(plots_path, "correlations.csv")
    )

    # Age distribution
    plt.figure(figsize=(12, 8))
    plt.hist(data["Age"])
    plt.xlabel("Age")
    plt.ylabel("Number of customers")
    plt.title("Customer Age Distribution")

    plt.savefig(
        os.path.join(plots_path, "age_distribution.png")
    )

    plt.close()

    # Income vs credit card spending
    plt.figure(figsize=(12, 7))

    plt.scatter(
        data["Income"],
        data["CCAvg"],
        s=12,
        alpha=0.25,
        color="steelblue"
    )

    plt.title("Annual Income vs Average Credit Card Spending")
    plt.xlabel("Annual Income ($000)")
    plt.ylabel("Average Credit Card Spending ($000)")
    plt.grid(alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        os.path.join(plots_path, "income_vs_ccavg.png")
    )

    plt.close()

    # Income vs personal loan acceptance
    plt.figure(figsize=(12, 8))

    plt.scatter(data["Income"], data["Personal Loan"])

    plt.xlabel("Annual income ($000)")
    plt.ylabel("Personal loan acceptance")
    plt.title("Income vs Personal Loan Acceptance")

    plt.savefig(
        os.path.join(plots_path, "income_vs_loan.png")
    )

    plt.close()

    # Income distribution by personal loan acceptance
    plt.figure(figsize=(12, 8))

    data.boxplot(column="Income", by="Personal Loan")

    plt.xlabel("Personal loan acceptance")
    plt.ylabel("Annual income ($000)")
    plt.title("Income by Personal Loan Acceptance")
    plt.suptitle("")

    plt.savefig(
        os.path.join(plots_path, "income_boxplot.png")
    )

    plt.close()

    print("\nDataset exploration completed.")