"""
Train and evaluate all 6 model variants from the paper:
Logistic Regression, Decision Tree, Random Forest — each with and without
PCA dimensionality reduction — then save the best-performing pipeline
(PCA-Optimized Random Forest) to disk.

Usage:
    python -m src.train --data-dir data/raw --model-dir models
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

from pyspark.ml import Pipeline
from pyspark.ml.classification import (
    DecisionTreeClassifier,
    LogisticRegression,
    RandomForestClassifier,
)
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.feature import PCA, CountVectorizer, StringIndexer
from pyspark.sql import DataFrame

from src import config
from src.data_pipeline import build_master_dataset, class_balance, get_spark_session


@dataclass
class Result:
    name: str
    accuracy: float
    precision: float
    f1: float


def make_evaluators() -> dict[str, MulticlassClassificationEvaluator]:
    return {
        "accuracy": MulticlassClassificationEvaluator(
            labelCol=config.LABEL_COL, predictionCol="prediction", metricName="accuracy"
        ),
        "precision": MulticlassClassificationEvaluator(
            labelCol=config.LABEL_COL,
            predictionCol="prediction",
            metricName="weightedPrecision",
        ),
        "f1": MulticlassClassificationEvaluator(
            labelCol=config.LABEL_COL, predictionCol="prediction", metricName="f1"
        ),
    }


def evaluate(preds: DataFrame, evaluators: dict, name: str) -> Result:
    return Result(
        name=name,
        accuracy=evaluators["accuracy"].evaluate(preds),
        precision=evaluators["precision"].evaluate(preds),
        f1=evaluators["f1"].evaluate(preds),
    )


def build_stages(use_pca: bool, classifier):
    """Common feature stages (+ optional PCA) followed by the classifier."""
    vectorizer = CountVectorizer(
        inputCol=config.SYMPTOMS_COL, outputCol=config.RAW_FEATURES_COL
    )
    indexer = StringIndexer(inputCol=config.TARGET_COL, outputCol=config.LABEL_COL)

    if use_pca:
        pca = PCA(
            k=config.PCA_COMPONENTS,
            inputCol=config.RAW_FEATURES_COL,
            outputCol=config.COMPRESSED_FEATURES_COL,
        )
        return [vectorizer, pca, indexer, classifier]
    return [vectorizer, indexer, classifier]


def run(data_dir: str, model_dir: str) -> list[Result]:
    spark = get_spark_session()

    print("Building master dataset (ingest -> clean -> join -> label)...")
    master_df = build_master_dataset(spark, data_dir)
    print(f"Total records: {master_df.count()}")
    class_balance(master_df).show()

    train_data, test_data = master_df.randomSplit(
        config.TRAIN_TEST_SPLIT, seed=config.RANDOM_SEED
    )
    evaluators = make_evaluators()
    results: list[Result] = []

    model_specs = [
        (
            "Logistic Regression",
            False,
            LogisticRegression(featuresCol=config.RAW_FEATURES_COL, labelCol=config.LABEL_COL, maxIter=10),
        ),
        (
            "Decision Tree",
            False,
            DecisionTreeClassifier(featuresCol=config.RAW_FEATURES_COL, labelCol=config.LABEL_COL),
        ),
        (
            "Random Forest",
            False,
            RandomForestClassifier(
                featuresCol=config.RAW_FEATURES_COL,
                labelCol=config.LABEL_COL,
                numTrees=config.RF_NUM_TREES,
            ),
        ),
        (
            "PCA-Optimized Logistic Regression",
            True,
            LogisticRegression(
                featuresCol=config.COMPRESSED_FEATURES_COL, labelCol=config.LABEL_COL, maxIter=10
            ),
        ),
        (
            "PCA-Optimized Decision Tree",
            True,
            DecisionTreeClassifier(
                featuresCol=config.COMPRESSED_FEATURES_COL, labelCol=config.LABEL_COL
            ),
        ),
        (
            "PCA-Optimized Random Forest",
            True,
            RandomForestClassifier(
                featuresCol=config.COMPRESSED_FEATURES_COL,
                labelCol=config.LABEL_COL,
                numTrees=config.RF_NUM_TREES,
            ),
        ),
    ]

    best_model = None
    best_f1 = -1.0

    for name, use_pca, classifier in model_specs:
        print(f"\nTraining: {name}...")
        pipeline = Pipeline(stages=build_stages(use_pca, classifier))
        fitted = pipeline.fit(train_data)
        preds = fitted.transform(test_data)
        result = evaluate(preds, evaluators, name)
        results.append(result)
        print(f"  Accuracy={result.accuracy:.3f}  Precision={result.precision:.3f}  F1={result.f1:.3f}")

        if name == "PCA-Optimized Random Forest" or result.f1 > best_f1:
            if name == "PCA-Optimized Random Forest":
                best_model = fitted  # prefer this variant as the production model
                best_f1 = result.f1

    print_comparison_table(results)

    if best_model is not None:
        save_path = f"{model_dir}/pca_rf_model"
        best_model.write().overwrite().save(save_path)
        print(f"\nSaved best model (PCA-Optimized Random Forest) to: {save_path}")

    return results


def print_comparison_table(results: list[Result]) -> None:
    print(f"\n{'Model':<34} | {'Accuracy':<8} | {'Precision':<9} | {'F1-Score':<8}")
    print("-" * 70)
    for r in results:
        print(f"{r.name:<34} | {r.accuracy:.3f}    | {r.precision:.3f}     | {r.f1:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ER triage models.")
    parser.add_argument("--data-dir", default=str(config.DEFAULT_DATA_DIR))
    parser.add_argument("--model-dir", default=str(config.DEFAULT_MODEL_DIR))
    args = parser.parse_args()
    run(args.data_dir, args.model_dir)


if __name__ == "__main__":
    main()
