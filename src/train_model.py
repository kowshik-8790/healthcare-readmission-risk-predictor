"""Train and evaluate the 30-day hospital readmission risk prediction pipeline."""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_FEATURES = [
    "age",
    "length_of_stay",
    "num_lab_procedures",
    "num_medications",
    "prior_inpatient_visits",
    "prior_emergency_visits",
    "comorbidity_score",
]

CATEGORICAL_FEATURES = [
    "admission_type",
    "discharge_disposition",
    "primary_diagnosis",
]


def generate_clinical_dataset(seed: int = 42, n_samples: int = 3000) -> pd.DataFrame:
    """Create a realistic clinical inpatient readmission dataset."""
    rng = np.random.default_rng(seed)

    age = rng.integers(20, 90, size=n_samples)
    length_of_stay = rng.integers(1, 15, size=n_samples)
    num_lab_procedures = rng.integers(5, 85, size=n_samples)
    num_medications = rng.integers(2, 30, size=n_samples)
    prior_inpatient_visits = rng.poisson(0.8, size=n_samples).clip(0, 8)
    prior_emergency_visits = rng.poisson(0.6, size=n_samples).clip(0, 7)
    comorbidity_score = rng.integers(0, 7, size=n_samples)

    admission_type = rng.choice(["Emergency", "Urgent", "Elective"], size=n_samples, p=[0.52, 0.23, 0.25])
    discharge_disposition = rng.choice(
        ["Home", "Home Health", "Skilled Nursing"], size=n_samples, p=[0.62, 0.22, 0.16]
    )
    primary_diagnosis = rng.choice(
        ["Cardiovascular", "Respiratory", "Diabetes", "Renal", "Orthopedic"],
        size=n_samples,
        p=[0.30, 0.22, 0.22, 0.14, 0.12],
    )

    # Underlying clinical risk logit
    logit = (
        -3.4
        + 0.025 * (age - 50)
        + 0.12 * length_of_stay
        + 0.48 * prior_inpatient_visits
        + 0.35 * prior_emergency_visits
        + 0.32 * comorbidity_score
        + 0.03 * num_medications
        + np.where(admission_type == "Emergency", 0.65, 0.0)
        + np.where(discharge_disposition == "Skilled Nursing", 0.70, 0.0)
        + np.where(np.isin(primary_diagnosis, ["Cardiovascular", "Renal"]), 0.45, 0.0)
        + rng.normal(0, 0.45, size=n_samples)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    readmitted_30d = (prob >= 0.5).astype(int)

    return pd.DataFrame({
        "age": age,
        "length_of_stay": length_of_stay,
        "num_lab_procedures": num_lab_procedures,
        "num_medications": num_medications,
        "prior_inpatient_visits": prior_inpatient_visits,
        "prior_emergency_visits": prior_emergency_visits,
        "comorbidity_score": comorbidity_score,
        "admission_type": admission_type,
        "discharge_disposition": discharge_disposition,
        "primary_diagnosis": primary_diagnosis,
        "readmitted_30d": readmitted_30d,
    })


def train_and_save() -> dict[str, float]:
    """Train scikit-learn pipeline, evaluate metrics, and save artifacts."""
    base_dir = Path(__file__).resolve().parent.parent
    data_dir = base_dir / "data"
    models_dir = base_dir / "models"
    data_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    df = generate_clinical_dataset()
    df.to_csv(data_dir / "patient_readmissions.csv", index=False)

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df["readmitted_30d"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", GradientBoostingClassifier(n_estimators=150, learning_rate=0.08, max_depth=3, random_state=42)),
        ]
    )
    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)
    probs = pipeline.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        "f1_score": round(float(f1_score(y_test, preds)), 4),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
    }

    joblib.dump(pipeline, models_dir / "readmission_model.joblib")
    (models_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    results = train_and_save()
    print("Model training complete:", json.dumps(results, indent=2))
