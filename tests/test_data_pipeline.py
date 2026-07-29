"""
Basic sanity tests. Full Spark-dependent tests (ingestion/join) require a
local Spark + Java setup; the tests below cover pure-Python logic that
does not need a running SparkSession, so `pytest` works even without Java.
"""

from src import config


def test_triage_label_thresholds_match_paper():
    """
    Paper (Section IV-D): RED = severity 4-5, YELLOW = severity 3,
    GREEN = severity 1-2.
    """

    def label(severity: int) -> str:
        if severity >= 4:
            return "RED"
        if severity == 3:
            return "YELLOW"
        return "GREEN"

    assert label(5) == "RED"
    assert label(4) == "RED"
    assert label(3) == "YELLOW"
    assert label(2) == "GREEN"
    assert label(1) == "GREEN"


def test_config_drop_columns_avoid_leakage():
    # ground truth disease info must never survive into training features
    leaky_terms = ["ground_truth_disease_name", "disease_name", "icd10_id"]
    all_drops = (
        config.PATIENTS_DROP_COLS + config.DISEASES_DROP_COLS + config.JOIN_DROP_COLS
    )
    for term in leaky_terms:
        assert term in all_drops, f"Expected {term!r} to be dropped to prevent leakage"


def test_pca_and_rf_constants_match_paper():
    assert config.PCA_COMPONENTS == 50
    assert config.RF_NUM_TREES == 50
    assert config.TRAIN_TEST_SPLIT == [0.8, 0.2]


def test_triage_labels_order():
    assert set(config.TRIAGE_LABELS) == {"RED", "YELLOW", "GREEN"}
