import pytest

from src.preprocess import GROUP_LOADERS, LOADERS


@pytest.mark.parametrize("key,rows,cols", [("diabetes", 768, 8), ("heart", 302, 13), ("parkinsons", 195, 22)])
def test_shapes(key, rows, cols):
    X, y, info = LOADERS[key]()
    assert X.shape == (rows, cols)
    assert len(y) == rows
    assert set(y.unique()) == {0, 1}
    assert set(info) == set(X.columns)


def test_heart_duplicate_removed():
    X, _, _ = LOADERS["heart"]()
    assert not X.duplicated().any()


def test_heart_target_means_disease():
    """target is flipped so that 1 = disease: 138 diseased of 302 (UCI Cleveland)."""
    X, y, _ = LOADERS["heart"]()
    assert int(y.sum()) == 138
    # Disease should go with exercise angina and ST depression, not with high peak heart rate.
    assert X.loc[y == 1, "exang"].mean() > X.loc[y == 0, "exang"].mean()
    assert X.loc[y == 1, "oldpeak"].mean() > X.loc[y == 0, "oldpeak"].mean()
    assert X.loc[y == 1, "thalach"].mean() < X.loc[y == 0, "thalach"].mean()


def test_heart_choices_cover_data():
    X, _, info = LOADERS["heart"]()
    for col, meta in info.items():
        if "choices" in meta:
            assert set(X[col].unique()) <= set(meta["choices"]), col


def test_parkinsons_subjects():
    groups = GROUP_LOADERS["parkinsons"]()
    assert groups.nunique() == 32
    assert groups.notna().all()


def test_form_defaults_inside_range():
    for key, loader in LOADERS.items():
        _, _, info = loader()
        for feat, meta in info.items():
            assert meta["min"] <= meta["default"] <= meta["max"], (key, feat)
