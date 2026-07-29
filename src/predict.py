"""
Load a saved PySpark pipeline model and predict triage priority for a
new patient given a list of symptom/evidence codes.

Usage:
    python -m src.predict --model-dir models/pca_rf_model --symptoms E_55,E_101,E_204
"""

from __future__ import annotations

import argparse

from pyspark.ml import PipelineModel

from src.data_pipeline import get_spark_session

# Index -> label mapping produced by StringIndexer during training, ordered
# by descending frequency in the training set. This matches the class
# balance reported in the paper (RED most frequent, then YELLOW, then GREEN).
LABEL_ORDER = ["RED", "YELLOW", "GREEN"]


def load_model(model_dir: str) -> PipelineModel:
    return PipelineModel.load(model_dir)


def predict_one(model: PipelineModel, symptom_codes: list[str]) -> dict:
    spark = get_spark_session()
    df = spark.createDataFrame([(symptom_codes,)], ["symptoms_array"])
    pred_df = model.transform(df)
    row = pred_df.select("prediction", "probability").first()

    predicted_index = int(row["prediction"])
    label = LABEL_ORDER[predicted_index] if predicted_index < len(LABEL_ORDER) else "UNKNOWN"

    return {
        "symptoms": symptom_codes,
        "predicted_label": label,
        "probabilities": row["probability"].toArray().tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict ER triage priority.")
    parser.add_argument("--model-dir", required=True, help="Path to a saved PipelineModel")
    parser.add_argument(
        "--symptoms",
        required=True,
        help="Comma-separated symptom/evidence codes, e.g. E_55,E_101,E_204",
    )
    args = parser.parse_args()

    symptom_codes = [s.strip() for s in args.symptoms.split(",") if s.strip()]
    model = load_model(args.model_dir)
    result = predict_one(model, symptom_codes)

    print(f"Symptoms:  {result['symptoms']}")
    print(f"Predicted priority: {result['predicted_label']}")
    print(f"Class probabilities: {result['probabilities']}")


if __name__ == "__main__":
    main()
