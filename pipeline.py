
import sys

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
RAW_FEATURES = ["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate"]
ENGINEERED_FEATURES = ["PulsePressure", "MAP"]
ALL_FEATURES = RAW_FEATURES + ENGINEERED_FEATURES
TARGET = "RiskLevel"

TEST_SIZE = 0.2
RANDOM_STATE = 42
class BloodPressureFeatures(BaseEstimator, TransformerMixin):
    """Adds two features made from blood pressure.

    PulsePressure = SystolicBP - DiastolicBP
    MAP (Mean Arterial Pressure) = DiastolicBP + PulsePressure / 3

    It has nothing to learn from the data, so fit() does nothing. It lives
    inside the Pipeline so the same steps run for training, test and the web app.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=RAW_FEATURES)
        X = X.copy()
        X["PulsePressure"] = X["SystolicBP"] - X["DiastolicBP"]
        X["MAP"] = X["DiastolicBP"] + X["PulsePressure"] / 3
        return X
def build_preprocessor():
    """ColumnTransformer: SimpleImputer (median) then StandardScaler on all 8 numeric columns."""
    numeric_steps = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        transformers=[("num", numeric_steps, ALL_FEATURES)],
        remainder="drop",
    )
def build_pipeline(model):
    """Return the complete scikit-learn Pipeline with the given classifier at the end."""
    return Pipeline(
        steps=[
            ("features", BloodPressureFeatures()),
            ("preprocess", build_preprocessor()),
            ("model", model),
        ]
    )


def build_preprocessing_pipeline():
    """Same pipeline without a model (useful to inspect the transformed features)."""
    return Pipeline(
        steps=[
            ("features", BloodPressureFeatures()),
            ("preprocess", build_preprocessor()),
        ]
    )
def load_and_split(csv_path):
    """Load the CSV and return X_train, X_test, y_train, y_test.

    - strips spaces from column names and checks all required columns exist
    - drops duplicate rows (safety net; Role 1 already cleans them) so the same
      row can never appear in both train and test
    - 80/20 stratified split with random_state=42
    The test set must stay untouched until the final evaluation.
    """
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    missing = [c for c in RAW_FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in CSV: {missing}")

    df = df.drop_duplicates().reset_index(drop=True)

    X = df[RAW_FEATURES]
    y = df[TARGET].str.strip()

    return train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/maternal_clean.csv"
    X_train, X_test, y_train, y_test = load_and_split(path)
    print("Train:", X_train.shape, "| Test:", X_test.shape)
    print("Train class share:\n", y_train.value_counts(normalize=True).round(3))
    print("Test class share:\n", y_test.value_counts(normalize=True).round(3))

    prep = build_preprocessing_pipeline().fit(X_train)
    Xt = prep.transform(X_train)
    print("Transformed train shape:", Xt.shape, "(8 features expected)")
    print("Scaled means ~0:", Xt.mean(axis=0).round(2))
    print("Scaled stds  ~1:", Xt.std(axis=0).round(2))
    