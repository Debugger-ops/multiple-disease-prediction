import numpy as np

from src.preprocess import LOADERS, load_parkinsons_groups
from src.train import CV_FOLDS, cv_splits, holdout_split, make_pipeline


def test_parkinsons_holdout_has_no_subject_overlap():
    X, y, _ = LOADERS["parkinsons"]()
    g = load_parkinsons_groups()
    tr, te = holdout_split(X, y, g)
    assert not set(g.iloc[tr]) & set(g.iloc[te])
    assert g.iloc[te].nunique() == 7


def test_parkinsons_cv_folds_are_grouped():
    X, y, _ = LOADERS["parkinsons"]()
    g = load_parkinsons_groups()
    folds = cv_splits(X, y, g, seed=1000)
    assert len(folds) == CV_FOLDS
    for tr, va in folds:
        assert not set(g.iloc[tr]) & set(g.iloc[va])


def test_holdout_is_stratified_for_diabetes():
    X, y, _ = LOADERS["diabetes"]()
    tr, te = holdout_split(X, y, None)
    assert len(te) == round(0.2 * len(y))
    assert abs(y.iloc[tr].mean() - y.iloc[te].mean()) < 0.02


def test_cv_folds_are_disjoint_and_complete():
    X, y, _ = LOADERS["heart"]()
    folds = cv_splits(X, y, None, seed=1)
    val = np.concatenate([va for _, va in folds])
    assert sorted(val) == list(range(len(y)))


def test_pipeline_smote_runs_after_preprocessing_and_fits_end_to_end():
    X, y, _ = LOADERS["heart"]()
    pipe = make_pipeline("heart", "Logistic Regression", {"C": 1.0, "penalty": "l2"}, True, 5)
    names = [n for n, _ in pipe.steps]
    assert names.index("impute") < names.index("scaler") < names.index("smote") < names.index("model")
    pipe.fit(X.iloc[:240], y.iloc[:240])
    proba = pipe.predict_proba(X.iloc[240:])
    assert proba.shape == (len(X) - 240, 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
