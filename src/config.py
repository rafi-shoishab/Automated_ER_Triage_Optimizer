"""
Shared configuration: file paths, column names, and constants used across
the data pipeline, training, and prediction scripts.
"""

from pathlib import Path

# --- Paths -------------------------------------------------------------

DEFAULT_DATA_DIR = Path("data/raw")
DEFAULT_MODEL_DIR = Path("models")

PATIENTS_CSV = "patients.csv"
PATIENT_EVIDENCES_CSV = "patient_evidences.csv"
DISEASES_CSV = "diseases.csv"

# --- Columns dropped during cleaning (see paper, Section IV-B) --------
# Guiding principle: drop anything a triage nurse would not know when the
# patient first walks in, to avoid data leakage.

PATIENTS_DROP_COLS = [
    "ground_truth_disease_name",
    "num_differential_diagnoses",
    "initial_evidence_raw",
    "split",
]

PATIENT_EVIDENCES_DROP_COLS = [
    "evidence_raw",
    "split",
]

DISEASES_DROP_COLS = [
    "disease_name",
    "disease_name_en",
    "icd10_id",
    "num_defined_symptoms",
    "num_defined_antecedents",
]

JOIN_DROP_COLS = [
    "patient_id",
    "ground_truth_disease_id",
    "disease_id",
]

# --- Modeling constants --------------------------------------------------

PCA_COMPONENTS = 50
RF_NUM_TREES = 50
TRAIN_TEST_SPLIT = [0.8, 0.2]
RANDOM_SEED = 42

TRIAGE_LABELS = ["GREEN", "YELLOW", "RED"]

SYMPTOMS_COL = "symptoms_array"
RAW_FEATURES_COL = "raw_features"
COMPRESSED_FEATURES_COL = "compressed_features"
LABEL_COL = "label"
TARGET_COL = "triage_priority"
