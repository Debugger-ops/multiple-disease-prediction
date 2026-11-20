"""
Multiple Disease Prediction System -- Streamlit web app.

Single-interface app (per synopsis Step 5 / objective #6): user picks a
disease, fills in a form of clinical parameters, and receives an instant
ML-based risk prediction with a SHAP-based plain-language explanation.

Run:
    streamlit run app.py
"""

import os
import json
import math
import html

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go

from src.preprocess import LOADERS, DISEASE_DISPLAY_NAMES
from src.explain import get_explainer, explain_instance, plain_language_summary

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

st.set_page_config(page_title="Multiple Disease Prediction System", page_icon="🩺", layout="wide")

RESULT_CARD_CSS = """
<style>
.risk-card {
    display: flex;
    align-items: center;
    gap: 1.5rem;
    padding: 1.5rem 1.75rem;
    border-radius: 16px;
    background: var(--secondary-background-color);
    border: 1px solid rgba(128, 128, 128, 0.18);
    margin-bottom: 0.75rem;
}
.risk-gauge {
    position: relative;
    width: 110px;
    height: 110px;
    min-width: 110px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
}
.risk-gauge::before {
    content: "";
    position: absolute;
    inset: 11px;
    border-radius: 50%;
    background: var(--background-color);
}
.risk-gauge-value {
    position: relative;
    z-index: 1;
    text-align: center;
    line-height: 1.15;
}
.risk-gauge-value .risk-num {
    display: block;
    font-size: 1.55rem;
    font-weight: 700;
}
.risk-gauge-value .risk-unit {
    display: block;
    font-size: 0.65rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    opacity: 0.6;
}
.risk-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.3rem 0.8rem;
    border-radius: 999px;
    font-weight: 600;
    font-size: 0.92rem;
    line-height: 1.4;
}
.risk-disease-name {
    margin-top: 0.4rem;
    font-size: 0.85rem;
    opacity: 0.7;
}
.risk-model-caption {
    margin-top: 0.65rem;
    font-size: 0.8rem;
    opacity: 0.55;
}
.risk-verdict {
    margin-top: 0.5rem;
    font-size: 0.85rem;
    opacity: 0.8;
}
.hero {
    padding: 1.6rem 1.9rem;
    border-radius: 18px;
    margin-bottom: 1.1rem;
    background: linear-gradient(120deg, rgba(14, 116, 144, 0.18), rgba(99, 102, 241, 0.16));
    border: 1px solid rgba(128, 128, 128, 0.18);
}
.hero h1 {
    margin: 0 0 0.35rem 0;
    padding: 0;
    font-size: 2rem;
    line-height: 1.2;
}
.hero p {
    margin: 0 0 0.8rem 0;
    opacity: 0.8;
    max-width: 52rem;
}
.chip {
    display: inline-block;
    margin: 0 0.4rem 0.3rem 0;
    padding: 0.2rem 0.75rem;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 600;
    background: rgba(128, 128, 128, 0.16);
}
.factor {
    display: grid;
    grid-template-columns: minmax(0, 1.5fr) minmax(0, 1fr) 4.2rem;
    align-items: center;
    gap: 0.75rem;
    padding: 0.45rem 0;
    border-bottom: 1px solid rgba(128, 128, 128, 0.14);
    font-size: 0.9rem;
}
.factor:last-child { border-bottom: none; }
.f-label { line-height: 1.3; }
.f-label small { display: block; opacity: 0.6; }
.f-bar {
    height: 8px;
    border-radius: 999px;
    background: rgba(128, 128, 128, 0.16);
    overflow: hidden;
}
.f-fill { height: 100%; border-radius: 999px; }
.f-val { text-align: right; font-variant-numeric: tabular-nums; font-weight: 600; }
div[data-testid="stMetric"] {
    padding: 0.7rem 0.9rem;
    border-radius: 12px;
    border: 1px solid rgba(128, 128, 128, 0.18);
    background: var(--secondary-background-color);
}
button[kind="primary"] { font-weight: 600; }
</style>
"""


# --------------------------------------------------------------------------- #
# Caching: load model artifacts once per disease
# --------------------------------------------------------------------------- #
@st.cache_resource
def load_artifacts(disease_key: str):
    model = joblib.load(os.path.join(MODELS_DIR, f"{disease_key}_model.pkl"))
    # Full fitted preprocessing pipeline (zero->NaN, feature engineering,
    # imputation, scaling) -- identical to what the model saw in training.
    preprocessor = joblib.load(os.path.join(MODELS_DIR, f"{disease_key}_preprocessor.pkl"))
    meta = joblib.load(os.path.join(MODELS_DIR, f"{disease_key}_meta.pkl"))
    explainer = get_explainer(model, meta["X_train_res_sample"])
    return model, preprocessor, meta, explainer


@st.cache_data
def load_comparison(disease_key: str):
    path = os.path.join(RESULTS_DIR, f"{disease_key}_comparison.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


@st.cache_data
def load_curves(disease_key: str):
    path = os.path.join(RESULTS_DIR, f"{disease_key}_curves.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def _number_format(step: float) -> str:
    """Decimals that match the input step: 1.0 -> %.0f, 0.1 -> %.1f, 0.01 -> %.2f."""
    if step <= 0:
        return "%.3f"
    decimals = min(6, max(0, math.ceil(-math.log10(step) - 1e-9)))
    return f"%.{decimals}f"


def _reset_form(disease_key: str, feature_info: dict, feature_names: list):
    for feat in feature_names:
        info = feature_info[feat]
        default = info["default"]
        if "choices" not in info and not (isinstance(default, int) and float(info["step"]).is_integer()):
            default = float(default)
        st.session_state[f"{disease_key}_{feat}"] = default
    st.session_state.pop(f"{disease_key}_result", None)


def render_input_form(disease_key: str, feature_info: dict, feature_names: list):
    head, reset = st.columns([3, 1])
    head.subheader("Enter Clinical Parameters")
    reset.button("↺ Reset", key=f"{disease_key}_reset", on_click=_reset_form,
                 args=(disease_key, feature_info, feature_names), width="stretch",
                 help="Restore the typical default values")
    values = {}
    cols = st.columns(2)
    for i, feat in enumerate(feature_names):
        info = feature_info[feat]
        col = cols[i % 2]
        with col:
            if "choices" in info:
                choice_keys = list(info["choices"].keys())
                idx = choice_keys.index(info["default"]) if info["default"] in choice_keys else 0
                sel = st.selectbox(
                    info["label"],
                    options=choice_keys,
                    index=idx,
                    format_func=lambda k, ch=info["choices"]: ch[k],
                    key=f"{disease_key}_{feat}",
                    help=info.get("help", ""),
                )
                values[feat] = sel
            else:
                is_int = isinstance(info["default"], int) and float(info["step"]).is_integer()
                if is_int:
                    val = st.number_input(
                        info["label"],
                        min_value=int(info["min"]),
                        max_value=int(info["max"]),
                        value=int(info["default"]),
                        step=int(info["step"]),
                        key=f"{disease_key}_{feat}",
                        help=info.get("help", ""),
                    )
                else:
                    val = st.number_input(
                        info["label"],
                        min_value=float(info["min"]),
                        max_value=float(info["max"]),
                        value=float(info["default"]),
                        step=float(info["step"]),
                        key=f"{disease_key}_{feat}",
                        help=info.get("help", ""),
                        format=_number_format(float(info["step"])),
                    )
                values[feat] = val
    return values


def render_shap_chart(summary_items, positive_label, negative_label):
    labels = [item["label"] for item in reversed(summary_items)]
    shap_vals = [item["shap_value"] for item in reversed(summary_items)]
    colors = ["#d62728" if v > 0 else "#2ca02c" for v in shap_vals]

    fig, ax = plt.subplots(figsize=(6, 0.6 * len(labels) + 1))
    ax.barh(labels, shap_vals, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("SHAP contribution (→ higher risk | → lower risk ←)")
    ax.set_title("Top factors influencing this prediction")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def render_factor_list(summary_items):
    max_abs = max((abs(i["shap_value"]) for i in summary_items), default=1.0) or 1.0
    rows = []
    for item in summary_items:
        up = item["direction"] == "increasing"
        color = "#dc2626" if up else "#16a34a"
        width = max(4.0, 100.0 * abs(item["shap_value"]) / max_abs)
        note = "raises the risk" if up else "lowers the risk"
        rows.append(
            f'<div class="factor"><div class="f-label">{html.escape(str(item["label"]))}'
            f'<small>{"⬆️" if up else "⬇️"} {note}</small></div>'
            f'<div class="f-bar"><div class="f-fill" style="width:{width:.0f}%;background:{color};"></div></div>'
            f'<div class="f-val" style="color:{color};">{item["shap_value"]:+.3f}</div></div>'
        )
    st.markdown("".join(rows), unsafe_allow_html=True)


def render_result_card(risk_pct: float, pred: int, disease_display: str, best_model_name: str):
    pct = max(0.0, min(100.0, risk_pct))
    if pct < 33:
        accent, accent_soft, label, icon = "#16a34a", "rgba(22, 163, 74, 0.12)", "Low risk indicator", "✅"
    elif pct < 66:
        accent, accent_soft, label, icon = "#d97706", "rgba(217, 119, 6, 0.14)", "Moderate risk indicator", "🟠"
    else:
        accent, accent_soft, label, icon = "#dc2626", "rgba(220, 38, 38, 0.12)", "High risk indicator", "⚠️"
    verdict = "Positive screen" if pred == 1 else "Negative screen"

    st.markdown(
        f"""
        <div class="risk-card">
            <div class="risk-gauge" style="background: conic-gradient({accent} {pct:.1f}%, rgba(128,128,128,0.18) {pct:.1f}% 100%);">
                <div class="risk-gauge-value">
                    <span class="risk-num">{pct:.1f}%</span>
                    <span class="risk-unit">risk</span>
                </div>
            </div>
            <div>
                <span class="risk-badge" style="background: {accent_soft}; color: {accent};">{icon} {label}</span>
                <div class="risk-disease-name">{html.escape(disease_display)}</div>
                <div class="risk-verdict">Model verdict at the 50% threshold: <b>{verdict}</b></div>
                <div class="risk-model-caption">Model used: {html.escape(best_model_name)} (best-performing model for this disease)</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_confusion_matrix(curves: dict, best_model_name: str, disease_key: str):
    model_names = list(curves.keys())
    default_idx = model_names.index(best_model_name) if best_model_name in model_names else 0
    selected_model = st.selectbox(
        "Model",
        options=model_names,
        index=default_idx,
        key=f"{disease_key}_cm_model",
    )

    cm = np.array(curves[selected_model]["confusion_matrix"])
    axis_labels = ["No disease (0)", "Disease (1)"]

    fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=axis_labels,
        y=axis_labels,
        text=cm.astype(str),
        texttemplate="%{text}",
        textfont={"size": 22},
        colorscale="Blues",
        hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
        showscale=False,
    ))
    fig.update_layout(
        xaxis_title="Predicted",
        yaxis_title="Actual",
        yaxis=dict(autorange="reversed"),
        height=420,
        margin=dict(t=20, b=10, l=10, r=10),
    )
    st.plotly_chart(fig, width='stretch', theme="streamlit")

    tn, fp = int(cm[0][0]), int(cm[0][1])
    fn, tp = int(cm[1][0]), int(cm[1][1])
    total = tn + fp + fn + tp
    st.caption(
        f"**{selected_model}** on the held-out test set ({total} patients): "
        f"{tp} true positives, {tn} true negatives, {fp} false positives, {fn} false negatives."
    )


def render_roc_curve(curves: dict, best_model_name: str, disease_key: str):
    fig = go.Figure()
    for name, data in curves.items():
        is_best = name == best_model_name
        fig.add_trace(go.Scatter(
            x=data["roc"]["fpr"],
            y=data["roc"]["tpr"],
            mode="lines",
            name=f"{name} (AUC={data['roc_auc']:.3f})",
            line=dict(width=3.5 if is_best else 1.5),
            hovertemplate="FPR: %{x:.3f}<br>TPR: %{y:.3f}<extra>" + name + "</extra>",
        ))
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode="lines",
        name="Random classifier",
        line=dict(dash="dash", color="gray", width=1),
        hoverinfo="skip",
    ))
    fig.update_layout(
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        xaxis=dict(range=[0, 1]),
        yaxis=dict(range=[0, 1.02]),
        height=460,
        margin=dict(t=20, b=10, l=10, r=10),
        legend=dict(x=0.42, y=0.08),
    )
    st.plotly_chart(fig, width='stretch', theme="streamlit")
    st.caption(
        "Curves closer to the top-left corner indicate stronger separation between classes — "
        "AUC = 1.0 is a perfect classifier, AUC = 0.5 is random guessing."
    )


def render_cv_chart(comparison: "pd.DataFrame", best_model_name: str, label: str = "F1"):
    fig = go.Figure()
    if f"Untuned CV {label}" in comparison.columns:
        fig.add_trace(go.Bar(
            x=comparison["Model"], y=comparison[f"Untuned CV {label}"], name="Untuned (default params)",
            marker_color="rgba(128,128,128,0.45)",
            hovertemplate="%{x}<br>Untuned CV " + label + ": %{y:.3f}<extra></extra>",
        ))
    fig.add_trace(go.Bar(
        x=comparison["Model"], y=comparison[f"CV {label} (mean)"], name="Tuned (Optuna)",
        error_y=dict(type="data", array=comparison[f"CV {label} (std)"], visible=True),
        text=comparison[f"CV {label} (mean)"].map(lambda v: f"{v:.3f}"), textposition="outside",
        cliponaxis=False,
        hovertemplate="%{x}<br>Tuned CV " + label + ": %{y:.3f} ± %{error_y.array:.3f}<extra></extra>",
    ))
    fig.update_layout(
        barmode="group", yaxis=dict(range=[0, 1.1], title=f"Cross-validated {label}"),
        height=440, margin=dict(t=20, b=10, l=10, r=10), legend=dict(orientation="h", y=1.08),
    )
    st.plotly_chart(fig, width='stretch', theme="streamlit")
    st.caption(
        f"Mean ± std of {label} over 3 × 5-fold cross-validation on the training split. "
        f"**{best_model_name}** has the highest mean CV {label} and is the deployed model. "
        "Grey bars show the same models with their default (untuned) hyperparameters."
    )


def render_performance_charts(comparison: "pd.DataFrame", curves: dict, best_model_name: str, disease_key: str,
                              selection_label: str = "F1"):
    metric_cols = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
    long_df = comparison.melt(id_vars="Model", value_vars=metric_cols, var_name="Metric", value_name="Score")

    has_cv = f"CV {selection_label} (mean)" in comparison.columns
    chart_options = ["Grouped bar", "Radar"] + (["Cross-validation"] if has_cv else [])
    if curves:
        chart_options += ["Confusion Matrix", "ROC Curve"]

    chart_type = st.radio(
        "Chart type",
        options=chart_options,
        horizontal=True,
        key=f"{disease_key}_perf_chart_type",
    )

    if chart_type == "Cross-validation":
        render_cv_chart(comparison, best_model_name, selection_label)
        return
    if chart_type == "Confusion Matrix":
        render_confusion_matrix(curves, best_model_name, disease_key)
        return
    if chart_type == "ROC Curve":
        render_roc_curve(curves, best_model_name, disease_key)
        return

    if chart_type == "Grouped bar":
        fig = px.bar(
            long_df,
            x="Metric",
            y="Score",
            color="Model",
            barmode="group",
            text=long_df["Score"].map(lambda v: f"{v:.3f}"),
            hover_data={"Score": ":.3f"},
        )
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_layout(
            yaxis=dict(range=[0, 1.08], title="Score"),
            xaxis_title=None,
            legend_title_text="Model",
            height=440,
            margin=dict(t=20, b=10, l=10, r=10),
            hovermode="closest",
        )
        for trace in fig.data:
            if trace.name == best_model_name:
                trace.marker.line = dict(width=2, color="black")
    else:
        fig = go.Figure()
        theta = metric_cols + [metric_cols[0]]
        for _, row in comparison.iterrows():
            values = [row[m] for m in metric_cols] + [row[metric_cols[0]]]
            is_best = row["Model"] == best_model_name
            fig.add_trace(go.Scatterpolar(
                r=values,
                theta=theta,
                name=row["Model"],
                fill="toself",
                opacity=0.85 if is_best else 0.4,
                line=dict(width=3 if is_best else 1.5),
                hovertemplate="%{theta}: %{r:.3f}<extra>%{fullData.name}</extra>",
            ))
        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
            height=460,
            margin=dict(t=30, b=10, l=10, r=10),
            legend_title_text="Model",
        )

    st.plotly_chart(fig, width='stretch', theme="streamlit")
    st.caption(f"**{best_model_name}** is highlighted — hover any point/bar for exact scores.")


def main():
    st.markdown(RESULT_CARD_CSS, unsafe_allow_html=True)
    st.markdown(
        """
        <div class="hero">
            <h1>🩺 Multiple Disease Prediction System</h1>
            <p>One interface to screen for diabetes, heart disease and Parkinson's disease from
            clinical measurements, with a plain-language explanation of every prediction.</p>
            <span class="chip">Diabetes</span><span class="chip">Heart disease</span>
            <span class="chip">Parkinson's disease</span><span class="chip">SHAP explanations</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Select Disease")
        disease_key = st.radio(
            "Choose a screening module:",
            options=list(DISEASE_DISPLAY_NAMES.keys()),
            format_func=lambda k: DISEASE_DISPLAY_NAMES[k],
        )
        st.warning(
            "Educational screening demo only. It is **not a medical diagnosis**. "
            "Consult a qualified healthcare professional."
        )
        with st.expander("How it works"):
            st.markdown(
                "Leak-free pipeline (imputation, scaling and SMOTE fit inside each training "
                "fold) · Logistic Regression, Random Forest, SVM and XGBoost tuned with "
                "Optuna · best model chosen by cross-validated F1 (balanced accuracy for "
                "Parkinson's) · SHAP explanations."
            )

    model, preprocessor, meta, explainer = load_artifacts(disease_key)
    feature_names = meta["feature_names"]
    feature_info = meta["feature_info"]
    best_model_name = meta["best_model_name"]

    tab_predict, tab_performance = st.tabs(["🔍 Predict", "📊 Model Performance"])

    with tab_predict:
        left, right = st.columns([3, 2])

        with left:
            values = render_input_form(disease_key, feature_info, feature_names)
            predict_clicked = st.button("Predict Risk", type="primary", width='stretch')

        with right:
            st.subheader("Result")
            if predict_clicked:
                x_row = pd.DataFrame([values])[feature_names]
                x_scaled = preprocessor.transform(x_row)

                proba = model.predict_proba(x_scaled)[0].astype(float)
                pred = int(np.argmax(proba))
                risk_pct = float(proba[1] * 100)

                disease_display = DISEASE_DISPLAY_NAMES[disease_key]
                render_result_card(risk_pct, pred, disease_display, best_model_name)

                st.markdown("#### Why this prediction? (SHAP explanation)")
                model_features = meta.get("model_feature_names", feature_names)
                label_info = {**feature_info, **meta.get("derived_feature_info", {})}
                contributions = explain_instance(explainer, model, x_scaled, model_features)
                summary_items = plain_language_summary(contributions, label_info, top_k=6)

                render_factor_list(summary_items)
                with st.expander("Show SHAP chart"):
                    render_shap_chart(summary_items, "Higher risk", "Lower risk")
            else:
                st.info("Fill in the parameters and click **Predict Risk** to see a result.")

    with tab_performance:
        st.subheader(f"Algorithm comparison — {DISEASE_DISPLAY_NAMES[disease_key]}")
        comparison = load_comparison(disease_key)
        curves = load_curves(disease_key)
        if comparison is not None:
            selection_label = meta.get("selection_label", "F1")
            best_rows = comparison[comparison["Model"] == best_model_name]
            if not best_rows.empty:
                b = best_rows.iloc[0]
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Deployed model", best_model_name)
                cv_col, sd_col = f"CV {selection_label} (mean)", f"CV {selection_label} (std)"
                if cv_col in b:
                    m2.metric(f"CV {selection_label}", f"{b[cv_col]:.3f}", f"± {b[sd_col]:.3f}", delta_color="off")
                m3.metric("Test accuracy", f"{b['Accuracy']:.1%}")
                m4.metric("Test ROC-AUC", f"{b['ROC-AUC']:.3f}")
            render_performance_charts(comparison, curves, best_model_name, disease_key, selection_label)

            num_cols = [c for c in comparison.columns if c != "Model"]
            sel_col = f"CV {selection_label} (mean)"
            highlight_col = sel_col if sel_col in comparison.columns else "F1-score"
            st.dataframe(
                comparison.style.format({c: "{:.3f}" for c in num_cols})
                .highlight_max(subset=[highlight_col], color="#c6f5c6"),
                width='stretch',
            )
            st.caption(
                f"Best model selected: **{best_model_name}** — highest mean cross-validated {selection_label} "
                f"({meta.get('cv_scheme', '5-fold CV')}) on the training split. "
                "Accuracy / Precision / Recall / F1-score / ROC-AUC columns are measured once on "
                "the untouched 20% hold-out test set; CV columns are mean ± std across folds."
            )
        else:
            st.warning("No comparison results found. Run `python -m src.train` first.")


if __name__ == "__main__":
    main()
