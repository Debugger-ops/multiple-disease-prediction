import os

import pytest

from app import _number_format

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.mark.parametrize("step,fmt", [(1.0, "%.0f"), (0.1, "%.1f"), (0.01, "%.2f"), (0.000123, "%.4f")])
def test_number_format_matches_step(step, fmt):
    assert _number_format(step) == fmt


def _models_present():
    return all(os.path.exists(os.path.join(ROOT, "models", f"{d}_meta.pkl"))
               for d in ("diabetes", "heart", "parkinsons"))


@pytest.mark.skipif(not _models_present(), reason="trained models not available")
@pytest.mark.parametrize("disease", ["diabetes", "heart", "parkinsons"])
def test_predict_flow_runs(disease):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=120).run()
    at.sidebar.radio[0].set_value(disease).run()
    labels = [b.label for b in at.button]
    at.button[labels.index("Predict Risk")].click().run()
    assert not at.exception
    page = " ".join(m.value for m in at.markdown)
    assert "risk-card" in page and page.count('class="factor"') == 6
