# Bank Personal Loan Classification

## 1. Project Overview

This project investigates the application of traditional machine
learning algorithms and neural networks to predict whether a bank
customer will accept a personal loan offer.

The project was developed as part of the Data Analysis course
at Vilnius University.

The main objective is to evaluate how data preprocessing,
class balancing and neural network architecture influence
classification performance.

The project consists of five parts:

1. Dataset exploration and quality assessment.
2. Traditional machine learning models.
3. Data transformation and class balancing.
4. Neural network development and experimentation.
5. Integration into a reproducible modelling pipeline.

## 2. Dataset

The dataset used in this project is the Bank Personal Loan dataset.

Source:
https://www.kaggle.com/datasets/ahmadrafiee/bank-personal-loan/data

The dataset contains 5,000 observations and 14 columns describing
bank customers and their financial characteristics.

The target variable is `Personal Loan`:

- 0 - Customer did not accept the personal loan offer.
- 1 - Customer accepted the personal loan offer.

The dataset contains:

- 4,520 negative observations (90.4%).
- 480 positive observations (9.6%).

The dataset is imbalanced, which motivates the investigation
of random oversampling.

The dataset file is located at:

`data/Bank_Personal_Loan_Modelling.csv`

### Dataset License

The Bank Personal Loan dataset is provided by Ahmad Rafiee
through Kaggle and is licensed under the Creative Commons
Attribution-ShareAlike 4.0 International (CC BY-SA 4.0) license.

Source:
https://www.kaggle.com/datasets/ahmadrafiee/bank-personal-loan/data

License:
https://creativecommons.org/licenses/by-sa/4.0/

The original dataset is redistributed without modification.
Data cleaning, transformation and oversampling are performed
programmatically during the modelling pipeline.

Any adapted versions of the dataset remain subject to
the CC BY-SA 4.0 license.

## 3. Project Structure

```text
BankPersonalLoan/
├── data/
│   └── Bank_Personal_Loan_Modelling.csv
├── models/
├── results/
├── Bank_Personal_Loan_Part1.ipynb
├── Bank_Personal_Loan_Part2.ipynb
├── Bank_Personal_Loan_Part3.ipynb
├── Bank_Personal_Loan_Part4.ipynb
├── exploration.py
├── preprocessing.py
├── traditional_models.py
├── neural_networks.py
├── training.py
├── evaluation.py
├── demo.py
├── requirements.txt
├── .gitignore
└── README.md
```

### Python Modules

| File | Description |
|---|---|
| exploration.py | Dataset exploration, statistics and visualization |
| preprocessing.py | Data loading, cleaning, transformation and oversampling |
| traditional_models.py | Traditional machine learning model training and evaluation |
| neural_networks.py | PyTorch neural network architectures |
| training.py | Neural network training and evaluation loops |
| evaluation.py | Results visualization, comparison and export |
| demo.py | Main entry point for the complete modelling pipeline |

The Jupyter notebooks contain the original experiments,
explanations, visualizations and individual conclusions.

## 4. Environment and Dependencies

The project was developed and tested using:

- Operating system: Windows 11
- Python: 3.12.10
- GPU: NVIDIA GeForce RTX 5070 Ti
- PyTorch: 2.11.0
- PyTorch CUDA build: 12.8

The required Python libraries are specified in `requirements.txt`.

The project supports both CPU and CUDA-enabled GPU execution.
The computational device is selected automatically.

A dedicated GPU is not required.

## 5. Installation

Download or clone the project and open a terminal in the
project directory.

### Create a virtual environment

```bash
python -m venv .venv
```

### Activate the virtual environment

Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source .venv/bin/activate
```

### Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Optional: CUDA-enabled PyTorch

To reproduce the original CUDA environment on a compatible
NVIDIA GPU, install the CUDA 12.8 build of PyTorch:

```bash
python -m pip install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
```

A compatible NVIDIA graphics driver is required.

For additional PyTorch installation options, refer to:

https://pytorch.org/get-started/locally/

## 6. Running the Demonstration

Execute the following command from the project directory:

```bash
python demo.py
```

The demonstration automatically performs the following steps:

1. Loads the dataset.
2. Performs dataset exploration and quality assessment.
3. Prepares training, validation and testing datasets.
4. Applies data cleaning and transformation.
5. Performs random oversampling.
6. Trains and evaluates traditional machine learning models.
7. Trains and evaluates three neural network configurations.
8. Generates visualizations and compares model performance.
9. Exports experimental results and trained neural networks.

No manual execution of Jupyter notebook cells is required.

## 7. Experimental Methodology

### 7.1. Dataset Exploration

The initial dataset analysis includes:

- Dataset dimensions and variable types.
- Missing values and duplicate records.
- Invalid negative experience values.
- Target class distribution.
- Descriptive statistics.
- Correlation analysis.
- Data visualizations.

### 7.2. Traditional Machine Learning

Two traditional classification algorithms are investigated:

- Logistic Regression.
- Decision Tree.

Each algorithm is evaluated using three configurations:

1. Baseline dataset.
2. Transformed dataset.
3. Transformed and oversampled dataset.

The dataset is divided into 80% training and 20% testing data
using stratified sampling.

### 7.3. Data Transformation

The following preprocessing techniques are applied:

- Conversion of CCAvg values to numerical format.
- Removal of ID and ZIP Code from the input features.
- Replacement of negative experience values with zero.
- Standardization of selected numerical features.
- One-hot encoding of the Education variable.
- Random oversampling of the minority class.

The baseline traditional models use the original features
after numerical conversion and feature selection.

The transformed configurations additionally apply experience
correction, standardization and one-hot encoding.

Preprocessing parameters are fitted using only the training
dataset. Oversampling is also performed exclusively on the
training dataset to prevent data leakage.

### 7.4. Neural Networks

Three fully connected neural network configurations are
implemented using PyTorch.

| Model | Architecture | Oversampling | Parameters |
|---|---|---|---:|
| Baseline NN | 13-32-16-1 | No | 993 |
| Experiment 1 | 13-32-16-1 | Yes | 993 |
| Experiment 2 | 13-64-32-16-1 | Yes | 3521 |

The neural network dataset is divided into:

- Training: 3,200 observations (64%).
- Validation: 800 observations (16%).
- Testing: 1,000 observations (20%).

All neural network configurations use the following
training settings:

| Hyperparameter | Value |
|---|---|
| Epochs | 50 |
| Batch size | 32 |
| Learning rate | 0.001 |
| Optimizer | Adam |
| Loss function | BCEWithLogitsLoss |
| Hidden layer activation | ReLU |
| Classification threshold | 0.5 |
| Random seed | 42 |

The best model checkpoint is selected according to the
highest validation F1-score and subsequently evaluated
on the testing dataset.

## 8. Experimental Results

### 8.1. Neural Network Validation Results

| Model | Loss | Accuracy | Precision | Recall | F1-score | Best Epoch |
|---|---:|---:|---:|---:|---:|---:|
| Baseline NN | 0.0523 | 98.63% | 98.53% | 87.01% | 92.41% | 50 |
| Experiment 1 | 0.0722 | 98.25% | 88.89% | 93.51% | 91.14% | 39 |
| Experiment 2 | 0.0634 | 98.50% | 93.33% | 90.91% | 92.11% | 20 |

### 8.2. Final Testing Results

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| DT - Oversampled | 98.70% | 91.09% | 95.83% | 93.40% |
| Baseline NN | 98.60% | 92.71% | 92.71% | 92.71% |
| DT - Transformed | 98.40% | 89.22% | 94.79% | 91.92% |
| DT - Baseline | 98.20% | 87.50% | 94.79% | 91.00% |
| Experiment 1 | 97.80% | 83.64% | 95.83% | 89.32% |
| Experiment 2 | 97.20% | 80.36% | 93.75% | 86.54% |
| LR - Transformed | 96.20% | 87.18% | 70.83% | 78.16% |
| LR - Baseline | 95.30% | 81.01% | 66.67% | 73.14% |
| LR - Oversampled | 90.50% | 50.29% | 91.67% | 64.94% |

The Decision Tree trained using the transformed and
oversampled dataset achieved the highest testing F1-score
of 93.40%.

Among the neural network configurations, the baseline
neural network achieved the highest testing F1-score
of 92.71%.

Random oversampling improved minority class recall in
the neural network experiments but reduced precision
and overall F1-score.

Increasing neural network complexity did not improve
testing performance compared to the baseline architecture.

## 9. Generated Outputs

The demonstration automatically creates the following
output directories:

```text
results/demo/
├── exploration/
├── plots/
├── baseline_history.csv
├── experiment1_history.csv
├── experiment2_history.csv
├── traditional_results.csv
├── validation_results.csv
├── test_results.csv
└── all_model_results.csv
```

```text
models/demo/
├── baseline_nn.pth
├── experiment1_nn.pth
├── experiment2_nn.pth
└── preprocessing.pkl
```

The generated visualizations include:

- Dataset exploration plots.
- Training and validation loss curves.
- Validation classification metrics.
- Neural network confusion matrices.
- Traditional model performance comparison.
- Neural network performance comparison.
- Overall classification model comparison.

The original notebook results are preserved because the
demonstration uses separate output directories.

Repeated execution of the demonstration replaces the
previous demonstration outputs.

## 10. Reproducibility and Limitations

A fixed random seed of 42 is used for dataset splitting,
random oversampling and neural network initialization.

The standalone demonstration was successfully tested
and reproduced the classification results obtained
during the original notebook experiments.

However, minor differences may occur when using different
hardware, operating systems, computational devices or
library versions.

The traditional machine learning models use 4,000 training
observations, while the neural networks use 3,200 training
observations and a separate validation dataset. Therefore,
the comparison does not use identical training dataset sizes.

The testing dataset is shared across the experiments.
As it was evaluated during multiple project stages,
it should not be considered a completely independent
external validation dataset.

Additionally, random oversampling introduces repeated
minority class observations, which may contribute to
overfitting.

The conclusions are based on a single dataset and a fixed
dataset split.

## 11. Conclusion

This project demonstrates a complete machine learning
pipeline, starting with dataset exploration and ending
with model evaluation and result export.

The experimental results show that data transformation,
class balancing and model complexity can significantly
influence classification performance.

However, more complex neural network architectures do not
necessarily produce better results. In this project, a
traditional Decision Tree achieved the highest testing
F1-score, while the baseline neural network demonstrated
competitive classification performance.

The standalone demonstration integrates all previous
project stages into a reproducible and automated
modelling pipeline.

## 12. License

The original source code and documentation of this project
are licensed under the MIT License. See the LICENSE file
for details.

The Bank Personal Loan dataset is separately licensed
under the Creative Commons Attribution-ShareAlike 4.0
International (CC BY-SA 4.0) license.

The MIT License does not apply to the dataset or other
third-party materials.