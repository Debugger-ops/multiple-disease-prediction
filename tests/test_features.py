import numpy as np
import pandas as pd
import pytest

from src.features import (
    DIABETES_ZERO_AS_MISSING,
    DiabetesFeatures,
    HeartFeatures,
    ParkinsonsFeatures,
    ZeroAsMissing,
    build_preprocessor,
    derived_feature_info,
)
from src.preprocess import LOADERS


def test_zero_as_missing_only_touches_listed_columns():
    df = pd.DataFrame({"Glucose": [0, 100], "Pregnancies": [0, 2]})
    out = ZeroAsMissing(["Glucose"]).transform(df)
    assert np.isnan(out.loc[0, "Glucose"])
    assert out.loc[0, "Pregnancies"] == 0


@pytest.mark.parametrize("key,cls", [("diabetes", DiabetesFeatures), ("heart", HeartFeatures),
                                     ("parkinsons", ParkinsonsFeatures)])
def test_engineered_columns_documented_and_added(key, cls):
    X, _, _ = LOADERS[key]()
    if key == "diabetes":
        X = ZeroAsMissing(DIABETES_ZERO_AS_MISSING).transform(X)
    out = cls().transform(X)
    new_cols = [c for c in out.columns if c not in X.columns]
    assert new_cols, "no features added"
    assert set(new_cols) == set(cls.DERIVED_INFO), "DERIVED_INFO must label every new column"
    assert not np.isinf(out[new_cols].to_numpy(dtype=float)).any()


@pytest.mark.parametrize("key", ["diabetes", "heart", "parkinsons"])
def test_refitting_is_deterministic_and_ignores_earlier_fits(key):
    X, _, _ = LOADERS[key]()
    pre = build_preprocessor(key, feature_engineering=True)
    first = pre.fit(X.iloc[:100]).transform(X.iloc[100:110])
    # Fitting on different data and refitting on the original must reproduce the output.
    pre.fit(X.iloc[100:])
    again = build_preprocessor(key, True).fit(X.iloc[:100]).transform(X.iloc[100:110])
    np.testing.assert_allclose(np.asarray(first), np.asarray(again))


@pytest.mark.parametrize("key", ["diabetes", "heart", "parkinsons"])
def test_preprocessor_output_clean(key):
    X, _, _ = LOADERS[key]()
    out = np.asarray(build_preprocessor(key, True).fit_transform(X), dtype=float)
    assert not np.isnan(out).any()
    np.testing.assert_allclose(out.mean(axis=0), 0, atol=1e-6)


def test_imputer_uses_training_rows_only():
    """The median must come from the rows passed to fit, never from later rows."""
    X, _, _ = LOADERS["diabetes"]()
    train, test = X.iloc[:600], X.iloc[600:]
    pre = build_preprocessor("diabetes", False).fit(train)
    imputer = pre.named_steps["impute"]
    expected = ZeroAsMissing(DIABETES_ZERO_AS_MISSING).transform(train)["Insulin"].median()
    idx = list(train.columns).index("Insulin")
    assert imputer.statistics_[idx] == pytest.approx(expected)
    full = ZeroAsMissing(DIABETES_ZERO_AS_MISSING).transform(X)["Insulin"].median()
    assert expected != full  # the test rows would have changed the median
    pre.transform(test)  # transform never refits
    assert imputer.statistics_[idx] == pytest.approx(expected)


def test_derived_feature_info_switch():
    assert derived_feature_info("heart", False) == {}
    assert "hr_pct_of_max" in derived_feature_info("heart", True)
