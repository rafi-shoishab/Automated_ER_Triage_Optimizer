"""
Data ingestion, cleaning, and distributed joins for the ER Triage Optimizer.

This mirrors the notebook's "Data Ingestion" -> "Data Cleaning" ->
"Distributed Joins" -> "Data Transformations" sections, refactored into
testable, reusable functions.
"""

from __future__ import annotations

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import col, collect_list, when

from src import config


def get_spark_session(app_name: str = "ERTriageOptimizer") -> SparkSession:
    """Create (or fetch) a local Spark session."""
    return (
        SparkSession.builder.appName(app_name)
        .master("local[*]")
        .config("spark.driver.memory", "4g")
        .getOrCreate()
    )


def ingest(spark: SparkSession, data_dir: str) -> tuple[DataFrame, DataFrame, DataFrame]:
    """Read the three raw CSVs into distributed DataFrames."""
    patients_df = spark.read.csv(
        f"{data_dir}/{config.PATIENTS_CSV}", header=True, inferSchema=True
    )
    patient_evidences_df = spark.read.csv(
        f"{data_dir}/{config.PATIENT_EVIDENCES_CSV}", header=True, inferSchema=True
    )
    diseases_df = spark.read.csv(
        f"{data_dir}/{config.DISEASES_CSV}", header=True, inferSchema=True
    )
    return patients_df, patient_evidences_df, diseases_df


def clean(
    patients_df: DataFrame, patient_evidences_df: DataFrame, diseases_df: DataFrame
) -> tuple[DataFrame, DataFrame, DataFrame]:
    """
    Drop columns that would leak the answer or that a triage nurse would not
    have access to at intake time (see config.py for the exact column lists).
    """
    patients_df = patients_df.drop(*config.PATIENTS_DROP_COLS)
    patient_evidences_df = patient_evidences_df.drop(*config.PATIENT_EVIDENCES_DROP_COLS)
    diseases_df = diseases_df.drop(*config.DISEASES_DROP_COLS)
    return patients_df, patient_evidences_df, diseases_df


def join_master(
    patients_df: DataFrame, patient_evidences_df: DataFrame, diseases_df: DataFrame
) -> DataFrame:
    """
    Aggregate each patient's symptoms into a single array (avoiding the
    "exploding join"), then join with patients and diseases to append the
    severity score. Drops temporary ID columns to prevent the model from
    memorizing specific patients.
    """
    patients_evidences_agg_df = patient_evidences_df.groupBy("patient_id").agg(
        collect_list("evidence_id").alias(config.SYMPTOMS_COL)
    )

    patients_with_symptoms_df = patients_df.join(
        patients_evidences_agg_df, on="patient_id", how="inner"
    )

    master_df = patients_with_symptoms_df.join(
        diseases_df,
        patients_with_symptoms_df.ground_truth_disease_id == diseases_df.disease_id,
        how="inner",
    ).drop(*config.JOIN_DROP_COLS)

    return master_df


def add_triage_labels(master_df: DataFrame) -> DataFrame:
    """
    Bin numeric severity (1-5) into RED (4-5) / YELLOW (3) / GREEN (1-2)
    triage priority classes.
    """
    return master_df.withColumn(
        config.TARGET_COL,
        when(col("severity") >= 4, "RED")
        .when(col("severity") == 3, "YELLOW")
        .otherwise("GREEN"),
    ).drop("severity")


def build_master_dataset(spark: SparkSession, data_dir: str) -> DataFrame:
    """Run the full ingestion -> cleaning -> join -> labeling pipeline."""
    patients_df, patient_evidences_df, diseases_df = ingest(spark, data_dir)
    patients_df, patient_evidences_df, diseases_df = clean(
        patients_df, patient_evidences_df, diseases_df
    )
    master_df = join_master(patients_df, patient_evidences_df, diseases_df)
    master_df = add_triage_labels(master_df)
    return master_df


def class_balance(master_df: DataFrame) -> DataFrame:
    """Return a DataFrame with triage_priority counts and percentages."""
    from pyspark.sql.functions import round as spark_round

    total = master_df.count()
    balance_df = master_df.groupBy(config.TARGET_COL).count()
    return balance_df.withColumn(
        "Percentage (%)", spark_round((col("count") / total) * 100, 2)
    )
