"""
Automated ER Triage Optimizer — demo app.

A simple patient-facing self-report form. If a trained PySpark pipeline
model is found under `models/pca_rf_model`, predictions come from it.
Otherwise the app falls back to a transparent rule-based heuristic so the
UI still works end-to-end without requiring Spark/Java to be installed.

Run with:
    streamlit run app/app.py
"""

from __future__ import annotations

import os
import sys

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MODEL_DIR = os.path.join("models", "pca_rf_model")

# A small demo symptom list with illustrative "severity weights" used only
# by the rule-based fallback below. Real training uses the actual
# evidence_id vocabulary from patient_evidences.csv, not this list.
DEMO_SYMPTOMS = {
    "Chest pain": 5,
    "Shortness of breath": 5,
    "Severe bleeding": 5,
    "Sudden confusion / slurred speech": 5,
    "High fever (>39.5°C)": 4,
    "Persistent vomiting": 3,
    "Abdominal pain": 3,
    "Moderate cut / laceration": 3,
    "Sprained ankle": 2,
    "Mild headache": 2,
    "Sore throat": 1,
    "Minor rash": 1,
    "Cough / runny nose": 1,
}

PRIORITY_COLOR = {
    "RED": "#e03131",
    "YELLOW": "#f2b705",
    "GREEN": "#2f9e44",
}

PRIORITY_MESSAGE = {
    "RED": "Immediate attention needed. Please notify a clinician now.",
    "YELLOW": "Urgent, but stable. You will be seen as soon as a bed is available.",
    "GREEN": "Non-urgent. You will be seen in the standard queue.",
}


@st.cache_resource
def try_load_spark_model():
    """Try to load the trained PySpark pipeline model. Returns None on failure."""
    try:
        from src.data_pipeline import get_spark_session
        from src.predict import load_model

        if not os.path.isdir(MODEL_DIR):
            return None
        get_spark_session()
        return load_model(MODEL_DIR)
    except Exception:
        return None


def rule_based_priority(selected_symptoms: list[str]) -> str:
    """Transparent fallback heuristic, used only when no trained model exists."""
    if not selected_symptoms:
        return "GREEN"
    max_severity = max(DEMO_SYMPTOMS[s] for s in selected_symptoms)
    if max_severity >= 4:
        return "RED"
    if max_severity == 3:
        return "YELLOW"
    return "GREEN"


def spark_model_priority(model, selected_symptoms: list[str]) -> str:
    from src.predict import predict_one

    # NOTE: in a real deployment, map each human-readable symptom to its
    # evidence_id from patient_evidences.csv before calling predict_one.
    result = predict_one(model, selected_symptoms)
    return result["predicted_label"]


def main() -> None:
    st.set_page_config(page_title="ER Triage Optimizer", page_icon="🏥", layout="centered")
    st.title("🏥 Automated ER Triage Optimizer")
    st.caption(
        "Research prototype — trained on synthetic data. Not for clinical use."
    )

    model = try_load_spark_model()
    if model is not None:
        st.success("Loaded trained PCA-Optimized Random Forest model.")
    else:
        st.warning(
            "No trained model found under `models/pca_rf_model`. "
            "Using a rule-based fallback so the demo still works. "
            "Run `python -m src.train` first to use the real model."
        )

    st.subheader("Self-report your symptoms")
    selected = st.multiselect(
        "Select all symptoms that apply:",
        options=list(DEMO_SYMPTOMS.keys()),
    )

    age = st.number_input("Age", min_value=0, max_value=120, value=30)
    sex = st.selectbox("Sex", ["Female", "Male", "Other / Prefer not to say"])

    if st.button("Get triage priority", type="primary"):
        if model is not None:
            priority = spark_model_priority(model, selected)
        else:
            priority = rule_based_priority(selected)

        color = PRIORITY_COLOR[priority]
        message = PRIORITY_MESSAGE[priority]

        st.markdown(
            f"""
            <div style="background-color:{color}; padding:1.5rem; border-radius:0.75rem;
                        text-align:center; color:white; margin-top:1rem;">
                <h2 style="margin:0;">{priority}</h2>
                <p style="margin:0.5rem 0 0 0;">{message}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()
    st.caption(
        "Built on the pipeline described in *Automating ER Triage using PCA "
        "Optimization in PySpark* (Hasan, Islam Refat, Shoishab, Farjana — BRAC University)."
    )


if __name__ == "__main__":
    main()
