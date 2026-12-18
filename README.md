# Cadence

Cadence — a vintage inspired ML pipeline that listens to the rhythm of maternal health. Predicts pregnancy risk (Low · Mid · High) from six vital signs using scikit learn, with a live web app.

## Pipeline

All preprocessing lives in [`pipeline.py`](pipeline.py). It is built as one scikit-learn `Pipeline`, so the same steps run in the same order for training, testing and for the web app.

### Data used

The pipeline reads `data/maternal_clean.csv` (451 rows, 6 features, no missing values, no duplicate rows). The cleaning itself is described in the Dataset section.

### Train/test split

- 80% training data and 20% test data (360 and 91 rows)
- Stratified split on `RiskLevel`, so every risk class has about the same share in both sets
- `random_state=42` for a reproducible split
- The test set is not used until the final evaluation

### Pipeline steps

| Step | Name in code | What it does |
|------|--------------|--------------|
| 1 | `features` | `BloodPressureFeatures`: creates two new features from blood pressure |
| 2 | `preprocess` | `ColumnTransformer`: `SimpleImputer` (median), then `StandardScaler` on all 8 numeric columns |
| 3 | `model` | The classifier, added by `build_pipeline(model)` |

### Engineered features

| Feature | Formula | Why |
|---------|---------|-----|
| Pulse Pressure | `SystolicBP - DiastolicBP` | Gap between upper and lower blood pressure |
| Mean Arterial Pressure (MAP) | `DiastolicBP + PulsePressure / 3` | Average pressure during one heartbeat cycle |

After this step the model sees 8 features: Age, SystolicBP, DiastolicBP, BS, BodyTemp, HeartRate, PulsePressure and MAP.

### Why a Pipeline?

- The imputer and scaler are fitted on the training data only. During cross-validation they are re-fitted inside every fold, so test or validation data never influences training (no data leakage).
- The same pipeline is saved with `joblib` and used by the API, so the web app transforms new input exactly like the training data.

### How to use

```python
from pipeline import load_and_split, build_pipeline
from sklearn.ensemble import RandomForestClassifier

X_train, X_test, y_train, y_test = load_and_split("data/maternal_clean.csv")

pipe = build_pipeline(RandomForestClassifier(class_weight="balanced", random_state=42))
pipe.fit(X_train, y_train)
```

For `GridSearchCV`, parameters of the classifier use the prefix `model__`, for example `model__n_estimators`.

The pipeline expects a pandas `DataFrame` with the columns `Age, SystolicBP, DiastolicBP, BS, BodyTemp, HeartRate`.

### Quick check

```bash
python pipeline.py
```

This prints the train/test shapes, the class shares in both sets and the shape of the transformed data (8 features, mean about 0 and standard deviation about 1).