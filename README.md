# Cadence — Maternal Health Risk Predictor

**A Machine Learning Pipeline for Maternal Health Risk Classification**

Cadence is a machine learning web application that predicts maternal health risk levels — **Low, Mid, or High** — using six basic health measurements. Built with Python and Scikit-learn, the project implements an end-to-end machine learning pipeline covering data preprocessing, feature engineering, model training, hyperparameter tuning, evaluation, and deployment.

The project aims to demonstrate how machine learning can be used to analyse maternal health indicators and provide an accessible educational risk-classification tool.

**Live Application:** [Cadence — Maternal Health Risk Predictor](https://cadence-frontend-sage.vercel.app)

---

## Table of Contents

- [Project Overview](#project-overview)
- [Problem Statement](#problem-statement)
- [Dataset](#dataset)
- [Features](#features)
- [Project Workflow](#project-workflow)
- [Machine Learning Pipeline](#machine-learning-pipeline)
- [Model Development](#model-development)
- [Model Evaluation](#model-evaluation)
- [Web Application](#web-application)
- [Technologies Used](#technologies-used)
- [Project Structure](#project-structure)
- [Installation and Setup](#installation-and-setup)
- [Usage](#usage)
- [Limitations](#limitations)
- [Team Members](#team-members)

---

## Project Overview

Cadence uses six maternal health measurements to classify pregnancy health risk into three categories:

- **Low Risk**
- **Mid Risk**
- **High Risk**

The application follows a complete Scikit-learn machine learning workflow. Instead of applying preprocessing and model training separately, all transformations and classification steps are integrated into a single reusable pipeline.

Three machine learning algorithms are evaluated using cross-validated hyperparameter tuning. The best-performing model is then evaluated on an independent test set and deployed through a web application.

The final trained pipeline is saved using Joblib and integrated with a FastAPI backend and a lightweight frontend.

## Problem Statement

Maternal health complications can become serious when early warning signs are overlooked. Measurements such as blood pressure, blood sugar, body temperature, and heart rate provide important information about a mother's health.

Cadence explores how these measurements can be analysed together using machine learning to identify potential maternal health risk levels.

**Objective:** Develop a machine learning model that predicts one of three maternal health risk categories based on six input measurements.

The application predicts an overall maternal health risk category. It does not diagnose or predict any specific pregnancy complication.

## Dataset

The project uses the **Maternal Health Risk Dataset** from the UCI Machine Learning Repository.

- **Source:** [UCI Machine Learning Repository — Maternal Health Risk Dataset](https://archive.ics.uci.edu/dataset/863/maternal+health+risk)
- **Original Dataset Size:** Approximately 1,000 records
- **Final Cleaned Dataset:** 451 records
- **Input Features:** 6
- **Target Variable:** RiskLevel
- **Missing Values:** None in the cleaned dataset
- **Duplicate Records:** Removed during data cleaning
- **License:** CC BY 4.0

The dataset contains maternal health measurements collected from hospitals and community clinics in rural Bangladesh using an IoT-based monitoring system.

### Dataset Features

| Feature | Description |
|---|---|
| Age | Age of the woman in years |
| SystolicBP | Upper blood pressure (mmHg) |
| DiastolicBP | Lower blood pressure (mmHg) |
| BS | Blood sugar level (mmol/L) |
| BodyTemp | Body temperature (°F) |
| HeartRate | Resting heart rate (beats per minute) |
| RiskLevel | Target classification: Low, Mid, or High |

The original dataset was explored and cleaned before model development. Duplicate records were removed to reduce redundancy and prevent identical records from appearing across the training and testing sets.

## Features

Cadence incorporates the following machine learning and application features:

- Data exploration and visualization.
- Duplicate detection and removal.
- Stratified train-test splitting.
- Custom feature engineering.
- Automated preprocessing using Scikit-learn.
- Multiple classification algorithms.
- Cross-validated hyperparameter optimization.
- Macro F1-based model selection.
- Independent test-set evaluation.
- Model serialization using Joblib.
- REST API integration using FastAPI.
- Interactive web interface for predictions.

## Project Workflow

The project follows a structured machine learning workflow:

1. **Data Exploration:** Analyse feature distributions, correlations, and class distribution.
2. **Data Cleaning:** Identify and remove duplicate records.
3. **Data Splitting:** Divide the dataset into training and testing sets using stratified sampling.
4. **Feature Engineering:** Generate additional blood pressure-related features.
5. **Preprocessing:** Handle missing values and scale numerical features.
6. **Model Training:** Train and compare multiple classification algorithms.
7. **Hyperparameter Tuning:** Optimise model parameters using GridSearchCV.
8. **Evaluation:** Assess the best model using independent test data.
9. **Deployment:** Save the trained pipeline and integrate it into a web application.

## Machine Learning Pipeline

The complete preprocessing and classification workflow is implemented in [`pipeline.py`](https://github.com/malaikahanif35-star/cadence/blob/main/pipeline.py).

A single Scikit-learn `Pipeline` ensures that the same transformations are applied consistently during training, testing, and prediction.

### 1. Train-Test Split

The cleaned dataset is divided into:

- **Training Set:** 80% (360 records)
- **Testing Set:** 20% (91 records)

A stratified split is performed using `RiskLevel` to preserve the distribution of all three classes.

`random_state=42` ensures reproducibility.

The test set remains untouched during training and hyperparameter tuning.

### 2. Feature Engineering

A custom transformer, `BloodPressureFeatures`, generates two additional features using the existing blood pressure measurements.

| Engineered Feature | Formula | Purpose |
|---|---|---|
| Pulse Pressure | SystolicBP − DiastolicBP | Represents the difference between systolic and diastolic pressure |
| Mean Arterial Pressure (MAP) | DiastolicBP + (Pulse Pressure / 3) | Estimates average arterial pressure during a cardiac cycle |

This increases the number of input features from six to eight.

### 3. Data Preprocessing

A `ColumnTransformer` handles numerical preprocessing through:

- **SimpleImputer:** Uses median imputation to handle missing numerical values.
- **StandardScaler:** Standardizes numerical features to a common scale.

After preprocessing, the model receives eight transformed numerical features.

### 4. Classification

The final stage of the pipeline contains the selected classification algorithm.

The pipeline is constructed through a reusable `build_pipeline(model)` function, allowing different classifiers to be evaluated without changing the preprocessing workflow.

### Why Use a Pipeline?

Using a single pipeline provides several advantages:

- Prevents data leakage by fitting preprocessing steps only on training data.
- Ensures transformations are repeated correctly during cross-validation.
- Keeps feature engineering, preprocessing, and classification together.
- Allows the entire trained workflow to be saved and reused.
- Ensures consistent predictions between model training and the deployed application.

## Model Development

Model training and hyperparameter optimization are implemented in [`train_model.py`](https://github.com/malaikahanif35-star/cadence/blob/main/train_model.py).

### Models Compared

Three classification algorithms were evaluated:

1. **Logistic Regression**
2. **Random Forest Classifier**
3. **Gradient Boosting Classifier**

### Hyperparameter Tuning

`GridSearchCV` was used to identify the best hyperparameters for each model.

The search process uses:

- **Cross-validation:** 5-fold stratified cross-validation.
- **Scoring Metric:** Macro F1-score.
- **Search Data:** Training set only.
- **Class Balancing:** `class_weight='balanced'` where supported.

Macro F1 was selected because the dataset contains an unequal distribution of risk categories. It gives equal importance to the F1-score of each class rather than allowing the majority class to dominate the evaluation.

The best-performing model was selected using its cross-validation performance and subsequently evaluated on the held-out test set.

### Best Model

**Random Forest Classifier** achieved the best overall cross-validation performance and was selected as the final model.

## Model Evaluation

The final Random Forest pipeline was evaluated on the independent test set.

### Overall Performance

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 0.69 (69%) |
| Macro F1-Score | 0.62 |

### Classification Report

| Risk Category | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Low Risk | 0.71 | 0.87 | 0.78 |
| Mid Risk | 0.50 | 0.29 | 0.36 |
| High Risk | 0.76 | 0.70 | 0.73 |

### Results Analysis

The Random Forest model achieved an accuracy of 69% and a macro F1-score of 0.62.

- **Low Risk:** Achieved the highest recall (0.87), indicating that most actual low-risk cases were correctly identified.
- **Mid Risk:** Was the most challenging category, with an F1-score of 0.36. This may be due to overlapping patterns between the middle and other risk categories.
- **High Risk:** Achieved an F1-score of 0.73, demonstrating comparatively stronger classification performance.

The results highlight the challenges of multiclass classification on a relatively small dataset, particularly when distinguishing between intermediate risk categories.

### Evaluation Outputs

The project generates the following evaluation artifacts:

- Model comparison results.
- Classification report.
- Confusion matrix.
- Evaluation metrics.

These outputs are stored in the `results/` directory.

## Web Application

Cadence includes a web interface that allows users to enter maternal health measurements and receive a predicted risk category.

**[Open the Live Application](https://cadence-frontend-sage.vercel.app)**

### How It Works

1. The user enters six health measurements:
   - Age
   - Systolic Blood Pressure
   - Diastolic Blood Pressure
   - Blood Sugar
   - Body Temperature
   - Heart Rate
2. The frontend sends the input values to the FastAPI backend through the `/predict` endpoint.
3. The backend loads the saved machine learning pipeline.
4. The pipeline processes the input and generates a prediction.
5. The predicted risk category is returned and displayed on the frontend.

The interface uses different visual indicators for each prediction:

- Green: Low Risk
- Amber: Mid Risk
- Red: High Risk

The application also handles invalid inputs and backend connection errors by displaying appropriate error messages.

### Deployment

| Component | Technology | Platform |
|---|---|---|
| Frontend | HTML, CSS, JavaScript | Vercel |
| Backend | FastAPI | Vercel |
| Machine Learning Model | Scikit-learn Pipeline | Joblib |

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning and preprocessing |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Joblib | Saving and loading the trained pipeline |
| FastAPI | Backend API development |
| HTML | Frontend structure |
| CSS | Frontend styling |
| JavaScript | Frontend functionality and API integration |
| Git & GitHub | Version control and collaboration |
| Render | Backend deployment |
| Vercel | Frontend deployment |

## Project Structure

```text
cadence/
│
├── data/
│   └── maternal_clean.csv
│
├── results/
│   ├── Model comparison results
│   ├── Classification report
│   ├── Confusion matrix
│   └── Evaluation metrics
│
├── frontend/
│   └── index.html
│
├── pipeline.py
├── train_model.py
├── cadence_model.joblib
│
└── README.md
```

*Note: The results directory contains the generated evaluation artifacts. The exact filenames may vary.*

## Installation and Setup

Follow these steps to run the project locally.

### Prerequisites

- Python 3.10 or later.
- pip (Python package installer).
- Git.
- A code editor such as Visual Studio Code.

### 1. Clone the Repository

```bash
git clone https://github.com/malaikahanif35-star/cadence.git
```

### 2. Navigate to the Project Directory

```bash
cd cadence
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows:**

```bash
venv\Scripts\activate
```

**macOS/Linux:**

```bash
source venv/bin/activate
```

### 4. Install Dependencies

Install the project dependencies:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib fastapi uvicorn
```

### 5. Run the Pipeline

To verify the preprocessing pipeline and train-test split:

```bash
python pipeline.py
```

### 6. Train the Model

Run the training and hyperparameter optimization process:

```bash
python train_model.py
```

After training, the best-performing pipeline is saved as:

```text
cadence_model.joblib
```

*Note: The backend API and frontend may require their respective configuration and environment variables to run locally.*

## Usage

The pipeline can also be imported and used directly in Python.

### Example

```python
import pandas as pd

from pipeline import load_and_split, build_pipeline
from sklearn.ensemble import RandomForestClassifier

# Load and split the dataset
X_train, X_test, y_train, y_test = load_and_split(
    "data/maternal_clean.csv"
)

# Build the machine learning pipeline
pipe = build_pipeline(
    RandomForestClassifier(
        class_weight="balanced",
        random_state=42
    )
)

# Train the pipeline
pipe.fit(X_train, y_train)

# Generate predictions
predictions = pipe.predict(X_test)

print(predictions)
```

For hyperparameter tuning, classifier parameters are accessed using the `model__` prefix in GridSearchCV.

For example:

```python
model__n_estimators
```

The pipeline expects a Pandas DataFrame containing the following input columns:

`Age, SystolicBP, DiastolicBP, BS, BodyTemp, HeartRate`

## Limitations

Although Cadence demonstrates a complete machine learning workflow, several limitations should be considered:

- **Small Dataset:** The cleaned dataset contains only 451 records, which limits the amount of information available for training.
- **Geographical Limitation:** The original dataset was collected in rural Bangladesh. Its patterns may not represent maternal populations in other geographical regions.
- **Class Imbalance:** Unequal representation of risk categories makes the intermediate risk class more difficult to classify.
- **General Risk Classification:** The model predicts an overall maternal health risk category rather than identifying individual medical conditions or complications.
- **Model Reliability:** Predictions are dependent on the quality, representativeness, and limitations of the original dataset.

**Important:** Cadence is an academic and educational project developed for machine learning demonstration purposes. It is not a clinically validated medical tool and must not be used as a substitute for professional medical advice, diagnosis, or treatment.

## Team Members

**BS Artificial Intelligence — University of Engineering and Technology (UET), Lahore**

| Team Member |
|---|
| Malaika Hanif |
| Abiha Younas |
| Eman Asghar |
| Areeba Nasir |
| Ayma Masood |

This project was collaboratively developed as part of the **Project 2: Scikit-learn ML Pipeline** coursework.

---

**Cadence — Listening to the Rhythm of Maternal Health.**

*A machine learning approach to maternal health risk classification.*
