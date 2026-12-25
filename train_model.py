"""
Cadence - Role 3: Modeling
--------------------------
Run from the repo root:   python train_model.py

What it does:
  1. Loads the cleaned dataset and splits it 80/20 (stratified, random_state=42)
  2. Builds one Pipeline per model: preprocessing (from pipeline.py) + classifier
  3. Tunes Logistic Regression, Random Forest and Gradient Boosting with
     GridSearchCV (5-fold CV, macro F1) on the TRAINING data only
  4. Picks the best model by CV score
  5. Tests that model ONCE on the held-out test set
  6. Saves cadence_model.joblib and all results into the results/ folder
"""

import glob
import json
import os

import joblib
import matplotlib

matplotlib.use("Agg")  # lets us save plots without opening a window
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from pipeline import build_preprocessing_pipeline as build_preprocessor, ALL_FEATURES

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
DATA_PATH = "data/maternal_clean.csv"

TARGET = "RiskLevel"
RANDOM_STATE = 42
TEST_SIZE = 0.2
PREFERRED_LABEL_ORDER = ["low risk", "mid risk", "high risk"]

os.makedirs("results", exist_ok=True)


def find_data_path():
    if DATA_PATH:
        return DATA_PATH
    files = glob.glob("data/*.csv")
    if len(files) != 1:
        raise SystemExit(
            f"Found {len(files)} csv files in data/: {files}. "
            "Set DATA_PATH at the top of train_model.py."
        )
    return files[0]


# ---------------------------------------------------------------------------
# 1. Load data and split
# ---------------------------------------------------------------------------
df = pd.read_csv(find_data_path())
df = df.drop_duplicates().reset_index(drop=True)
print("Data shape:", df.shape)
print(df[TARGET].value_counts(), "\n")

X = df.drop(columns=TARGET)
y = df[TARGET]

present = set(y.unique())
LABELS = [lab for lab in PREFERRED_LABEL_ORDER if lab in present]
if len(LABELS) != len(present):  # label names differ from expected: just sort them
    LABELS = sorted(present)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
)
print("Train rows:", len(X_train), "| Test rows:", len(X_test), "\n")

# ---------------------------------------------------------------------------
# 2. Models and the hyperparameters to try
#    "clf__" means: this setting belongs to the classifier step of the pipeline
# ---------------------------------------------------------------------------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

candidates = {
    "LogisticRegression": (
        LogisticRegression(max_iter=2000, class_weight="balanced"),
        {"clf__C": [0.01, 0.1, 1, 10, 100]},
    ),
    "RandomForest": (
        RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE),
        {
            "clf__n_estimators": [100, 300],
            "clf__max_depth": [None, 5, 10],
            "clf__min_samples_split": [2, 5],
        },
    ),
    "GradientBoosting": (  # has no class_weight option
        GradientBoostingClassifier(random_state=RANDOM_STATE),
        {
            "clf__n_estimators": [100, 200],
            "clf__learning_rate": [0.05, 0.1],
            "clf__max_depth": [2, 3],
        },
    ),
}

# ---------------------------------------------------------------------------
# 3. Hyperparameter search (training data only)
# ---------------------------------------------------------------------------
results = {}
fitted = {}

for name, (clf, grid) in candidates.items():
    print(f"Tuning {name} ...")
    pipe = Pipeline([("prep", build_preprocessor()), ("clf", clf)])
    search = GridSearchCV(pipe, grid, scoring="f1_macro", cv=cv, n_jobs=-1)
    search.fit(X_train, y_train)

    results[name] = {
        "cv_macro_f1": round(float(search.best_score_), 4),
        "best_params": {k: str(v) for k, v in search.best_params_.items()},
    }
    fitted[name] = search.best_estimator_
    print(f"  best CV macro F1 = {search.best_score_:.4f}")
    print(f"  best params      = {search.best_params_}\n")

# ---------------------------------------------------------------------------
# 4. Pick the winner by CV score (never by test score)
# ---------------------------------------------------------------------------
best_name = max(results, key=lambda n: results[n]["cv_macro_f1"])
best_model = fitted[best_name]
print("=" * 50)
print("WINNER:", best_name)
print("=" * 50, "\n")

pd.DataFrame(results).T.to_csv("results/model_comparison.csv")

# ---------------------------------------------------------------------------
# 5. Final evaluation on the test set (done once)
# ---------------------------------------------------------------------------
y_pred = best_model.predict(X_test)
test_acc = accuracy_score(y_test, y_pred)
test_f1 = f1_score(y_test, y_pred, average="macro")
report = classification_report(y_test, y_pred, labels=LABELS)

print(f"Test accuracy : {test_acc:.4f}")
print(f"Test macro F1 : {test_f1:.4f}\n")
print(report)

with open("results/classification_report.txt", "w") as f:
    f.write(f"Model: {best_name}\n")
    f.write(f"Accuracy: {test_acc:.4f}\nMacro F1: {test_f1:.4f}\n\n{report}")

cm = confusion_matrix(y_test, y_pred, labels=LABELS)
ConfusionMatrixDisplay(cm, display_labels=LABELS).plot(cmap="Blues")
plt.title(f"Confusion matrix - {best_name} (test set)")
plt.savefig("results/confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.close()

# ---------------------------------------------------------------------------
# 6. Save the model and the numbers
# ---------------------------------------------------------------------------
joblib.dump(best_model, "cadence_model.joblib")

with open("results/metrics.json", "w") as f:
    json.dump(
        {
            "winner": best_name,
            "cv_results": results,
            "test_accuracy": round(float(test_acc), 4),
            "test_macro_f1": round(float(test_f1), 4),
            "labels": LABELS,
            "feature_columns": list(X.columns),
        },
        f,
        indent=2,
    )

# Optional: feature importances for tree models (useful for the README)
clf_step = best_model.named_steps["clf"]
if hasattr(clf_step, "feature_importances_"):
    try:
        # the preprocessing keeps the column order of ALL_FEATURES (6 raw + PulsePressure + MAP)
        names = ALL_FEATURES
        imp = pd.Series(clf_step.feature_importances_, index=names).sort_values(ascending=False)
        imp.to_csv("results/feature_importances.csv", header=["importance"])
        print("\nFeature importances:\n", imp.round(3))
    except Exception as e:  # not critical, so never crash because of this
        print("\n(Skipped feature importances:", e, ")")

# Sanity check: reload the saved file and predict one example
reloaded = joblib.load("cadence_model.joblib")
print("\nReload test prediction:", reloaded.predict(X_test.iloc[[0]])[0])
print("\nDone. Saved cadence_model.joblib and files in results/")