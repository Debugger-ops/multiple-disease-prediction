"""
Leak-free preprocessing + feature engineering transformers (all three diseases).

Everything that *learns* from data (median imputation, scaling) now lives
inside a scikit-learn pipeline that is fit on the training fold only. The
previous version imputed diabetes zeros with the median of the WHOLE dataset
before the train/test split, which leaks a tiny amount of test-set
information into training -- small, but exactly the kind of thing a viva
examiner will ask about.

The fitted preprocessor is saved as `models/<disease>_preprocessor.pkl` and is
applied to raw form input in the app, so training and inference share the
exact same transformations.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Columns where a value of 0 is physiologically impossible in the Pima
# dataset and actually means "not measured".
DIABETES_ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


class ZeroAsMissing(BaseEstimator, TransformerMixin):
    """Replace 0 with NaN in the given columns (stateless)."""

    def __init__(self, columns=None):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        for col in self.columns or []:
            if col in X.columns:
                X[col] = X[col].astype(float).replace(0.0, np.nan)
        return X

    def set_output(self, *, transform=None):
        return self


class DiabetesFeatures(BaseEstimator, TransformerMixin):
    """
    Domain-motivated features for the Pima dataset (stateless, so no leakage).

    Runs BEFORE imputation so the missing-value indicators see the real gaps.
      - Insulin_missing / SkinThickness_missing : ~49% / ~30% of rows lack
        these measurements; whether a test was ordered can itself carry signal.
      - Glucose_x_BMI  : interaction of the two strongest single predictors.
      - Glucose_x_Insulin : glucose x insulin / 405 -- a HOMA-IR-style
        insulin-resistance proxy (Pima insulin is 2-hour, not fasting, so this
        is a proxy, not true HOMA-IR).
      - Glucose_ge_140 : 2-hour OGTT glucose in the WHO impaired-tolerance range.
      - BMI_ge_30      : WHO obesity threshold.
    """

    DERIVED_INFO = {
        "Insulin_missing": dict(label="Insulin not measured"),
        "SkinThickness_missing": dict(label="Skinfold thickness not measured"),
        "Glucose_x_BMI": dict(label="Glucose × BMI interaction"),
        "Glucose_x_Insulin": dict(label="Glucose × Insulin (insulin-resistance proxy)"),
        "Glucose_ge_140": dict(label="Glucose ≥ 140 mg/dL (impaired tolerance range)"),
        "BMI_ge_30": dict(label="BMI ≥ 30 (obese range)"),
        "Age_x_Glucose": dict(label="Age × Glucose interaction"),
        "Age_x_BMI": dict(label="Age × BMI interaction"),
        "Pregnancies_per_adult_year": dict(label="Pregnancies per adult year (since age 12)"),
        "Insulin_to_Glucose": dict(label="Insulin-to-glucose ratio"),
        "BP_ge_90": dict(label="Diastolic BP ≥ 90 (hypertensive range)"),
        "Age_ge_45": dict(label="Age ≥ 45 (ADA screening age)"),
    }

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        X["Insulin_missing"] = X["Insulin"].isna().astype(float)
        X["SkinThickness_missing"] = X["SkinThickness"].isna().astype(float)
        X["Glucose_x_BMI"] = X["Glucose"] * X["BMI"]
        X["Glucose_x_Insulin"] = X["Glucose"] * X["Insulin"] / 405.0
        # Keep NaN where the source is missing so the imputer handles it.
        X["Glucose_ge_140"] = np.where(X["Glucose"].isna(), np.nan, (X["Glucose"] >= 140).astype(float))
        X["BMI_ge_30"] = np.where(X["BMI"].isna(), np.nan, (X["BMI"] >= 30).astype(float))
        X["Age_x_Glucose"] = X["Age"] * X["Glucose"]
        X["Age_x_BMI"] = X["Age"] * X["BMI"]
        X["Pregnancies_per_adult_year"] = X["Pregnancies"] / np.maximum(X["Age"] - 12.0, 1.0)
        X["Insulin_to_Glucose"] = X["Insulin"] / X["Glucose"]
        X["BP_ge_90"] = np.where(X["BloodPressure"].isna(), np.nan, (X["BloodPressure"] >= 90).astype(float))
        X["Age_ge_45"] = (X["Age"] >= 45).astype(float)
        return X

    def set_output(self, *, transform=None):
        return self


class HeartFeatures(BaseEstimator, TransformerMixin):
    """
    Clinically motivated features for the Cleveland heart-disease data
    (stateless, so no leakage).

      - hr_pct_of_max     : peak heart rate as a share of the age-predicted
                            maximum (220 - age); a low share suggests poor
                            exercise capacity.
      - hr_reserve        : (220 - age) - thalach, the unused heart-rate headroom.
      - chol_ge_240       : cholesterol in the high range (>= 240 mg/dL).
      - bp_ge_140         : resting systolic BP in the hypertensive range.
      - oldpeak_ge_2      : marked ST depression (>= 2 mm).
      - age_ge_55         : older-age risk band.
      - ca_any            : at least one major vessel coloured.
      - exang_x_oldpeak   : exercise angina combined with ST depression.
      - chol_per_age      : cholesterol relative to age.
    """

    DERIVED_INFO = {
        "hr_pct_of_max": dict(label="Peak heart rate as % of age-predicted maximum"),
        "hr_reserve": dict(label="Unused heart-rate reserve (bpm)"),
        "chol_ge_240": dict(label="Cholesterol ≥ 240 mg/dL (high range)"),
        "bp_ge_140": dict(label="Resting BP ≥ 140 mm Hg (hypertensive range)"),
        "oldpeak_ge_2": dict(label="ST depression ≥ 2 mm"),
        "age_ge_55": dict(label="Age ≥ 55"),
        "ca_any": dict(label="Any major vessel coloured"),
        "exang_x_oldpeak": dict(label="Exercise angina × ST depression"),
        "chol_per_age": dict(label="Cholesterol relative to age"),
    }

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        predicted_max = np.maximum(220.0 - X["age"], 1.0)
        X["hr_pct_of_max"] = X["thalach"] / predicted_max
        X["hr_reserve"] = predicted_max - X["thalach"]
        X["chol_ge_240"] = (X["chol"] >= 240).astype(float)
        X["bp_ge_140"] = (X["trestbps"] >= 140).astype(float)
        X["oldpeak_ge_2"] = (X["oldpeak"] >= 2.0).astype(float)
        X["age_ge_55"] = (X["age"] >= 55).astype(float)
        X["ca_any"] = (X["ca"] > 0).astype(float)
        X["exang_x_oldpeak"] = X["exang"] * X["oldpeak"]
        X["chol_per_age"] = X["chol"] / np.maximum(X["age"], 1.0)
        return X

    def set_output(self, *, transform=None):
        return self


class ParkinsonsFeatures(BaseEstimator, TransformerMixin):
    """
    Voice-biomarker features for the UCI Parkinson's data (stateless).

    Jitter, shimmer and NHR are strongly right-skewed, so log versions are
    added; ratios and ranges capture relationships the raw columns hide.
    """

    DERIVED_INFO = {
        "Fo_range": dict(label="Fundamental-frequency range (max − min, Hz)"),
        "Fo_range_rel": dict(label="Frequency range relative to mean pitch"),
        "log_jitter": dict(label="Log jitter %"),
        "log_shimmer": dict(label="Log shimmer"),
        "log_NHR": dict(label="Log noise-to-harmonics ratio"),
        "jitter_shimmer_ratio": dict(label="Jitter-to-shimmer ratio"),
        "HNR_minus_NHR": dict(label="Harmonics-to-noise minus noise-to-harmonics"),
        "spread1_x_PPE": dict(label="Frequency variation 1 × pitch period entropy"),
    }

    EPS = 1e-9

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        X["Fo_range"] = X["MDVP:Fhi(Hz)"] - X["MDVP:Flo(Hz)"]
        X["Fo_range_rel"] = X["Fo_range"] / np.maximum(X["MDVP:Fo(Hz)"], self.EPS)
        X["log_jitter"] = np.log(np.maximum(X["MDVP:Jitter(%)"], self.EPS))
        X["log_shimmer"] = np.log(np.maximum(X["MDVP:Shimmer"], self.EPS))
        X["log_NHR"] = np.log(np.maximum(X["NHR"], self.EPS))
        X["jitter_shimmer_ratio"] = X["MDVP:Jitter(%)"] / np.maximum(X["MDVP:Shimmer"], self.EPS)
        X["HNR_minus_NHR"] = X["HNR"] - X["NHR"]
        X["spread1_x_PPE"] = X["spread1"] * X["PPE"]
        return X

    def set_output(self, *, transform=None):
        return self


_ENGINEERS = {
    "diabetes": DiabetesFeatures,
    "heart": HeartFeatures,
    "parkinsons": ParkinsonsFeatures,
}


def build_preprocessor_steps(disease_key: str, feature_engineering: bool = False) -> list:
    """(name, transformer) steps: raw DataFrame in -> scaled numpy array out."""
    steps = []
    if disease_key == "diabetes":
        steps.append(("zero_as_missing", ZeroAsMissing(DIABETES_ZERO_AS_MISSING)))
    if feature_engineering:
        steps.append(("features", _ENGINEERS[disease_key]()))
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    imputer.set_output(transform="pandas")  # keep column names for SHAP labels
    steps.append(("impute", imputer))
    steps.append(("scaler", StandardScaler()))
    return steps


def build_preprocessor(disease_key: str, feature_engineering: bool = False) -> Pipeline:
    return Pipeline(build_preprocessor_steps(disease_key, feature_engineering))


def model_feature_names(fitted_preprocessor: Pipeline, X_sample: pd.DataFrame) -> list:
    """Column names as seen by the model (raw + any engineered features)."""
    return list(fitted_preprocessor[:-1].transform(X_sample.head(1)).columns)


def derived_feature_info(disease_key: str, feature_engineering: bool) -> dict:
    if feature_engineering:
        return dict(_ENGINEERS[disease_key].DERIVED_INFO)
    return {}
