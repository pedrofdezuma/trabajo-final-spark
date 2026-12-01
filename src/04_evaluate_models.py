"""
Cargar los modelos entrenados, realizar inferencia sobre el conjunto de test
y calcular métricas de evaluación multiclase (Accuracy, F1-Score, Precision y Recall).
"""

import os
import csv
import time
from datetime import datetime
from pyspark import StorageLevel
from pyspark.sql import SparkSession
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.classification import (
    DecisionTreeClassificationModel,
    LogisticRegressionModel,
    RandomForestClassificationModel,
    MultilayerPerceptronClassificationModel,
)


def load_model(model_name, models_dir="models"):
    """Carga desde disco el modelo entrenado según su tipo."""
    path = f"{models_dir}/{model_name}"
    if model_name == "decision_tree":
        return DecisionTreeClassificationModel.load(path)
    elif model_name == "logistic_regression":
        return LogisticRegressionModel.load(path)
    elif model_name == "random_forest":
        return RandomForestClassificationModel.load(path)
    elif model_name == "mlp":
        return MultilayerPerceptronClassificationModel.load(path)
    else:
        raise ValueError(f"Modelo no reconocido: {model_name}")


def evaluate_model(model_name, test_data, models_dir="models"):
    """Ejecuta inferencia sobre test_data y devuelve las métricas y el tiempo de inferencia."""
    model = load_model(model_name, models_dir=models_dir)

    print(f"\nEvaluando {model_name}...")
    start = time.time()
    predictions = model.transform(test_data)
    predictions.printSchema()
   
    # Forzar la ejecución de la inferencia para medir el tiempo real
    predictions.count()
    inference_time = round(time.time() - start, 2)
    
    selected_predictions=predictions.select("label", "prediction").persist(StorageLevel.MEMORY_AND_DISK)
    selected_predictions.printSchema()
    selected_predictions.show(truncate=False)

    # Calcular métricas multiclase
    metric_names = ["accuracy", "f1", "weightedPrecision", "weightedRecall"]
    results = {}
    for m in metric_names:
        evaluator = MulticlassClassificationEvaluator(
            labelCol="label", predictionCol="prediction", metricName=m
        )
        results[m] = round(evaluator.evaluate(selected_predictions), 4)

    selected_predictions.unpersist()

    print(
        f"  Accuracy: {results['accuracy']:.4f} | "
        f"F1: {results['f1']:.4f} | "
        f"Precision: {results['weightedPrecision']:.4f} | "
        f"Recall: {results['weightedRecall']:.4f} | "
        f"Tiempo inferencia: {inference_time}s"
    )

    return results, inference_time


if __name__ == "__main__":
    spark = (
        SparkSession.builder
        .appName("LendingClub-Evaluate-Models")
        .master("local[4]")
        .config("spark.driver.memory", "4g")
        .getOrCreate()
    )

    # Cargar el conjunto de test guardado durante la preparación
    test_data = spark.read.parquet("data/lending_club_test").persist(StorageLevel.MEMORY_AND_DISK)
    num_test_rows = test_data.count()
    print(f"Filas de test cargadas: {num_test_rows}")

    models_to_evaluate = [
        "decision_tree",
        "logistic_regression",
        "random_forest",
        "mlp",
    ]

    os.makedirs("docs", exist_ok=True)
    csv_path = "docs/evaluation_metrics.csv"
    file_exists = os.path.exists(csv_path)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow([
                "timestamp", "test_rows", "modelo",
                "accuracy", "f1", "weighted_precision", "weighted_recall",
                "tiempo_inferencia_seg",
            ])

        for name in models_to_evaluate:
            metrics, inf_time = evaluate_model(name, test_data, models_dir="models")
            writer.writerow([
                timestamp, num_test_rows, name,
                metrics["accuracy"], metrics["f1"],
                metrics["weightedPrecision"], metrics["weightedRecall"],
                inf_time,
            ])

    print(f"\nMétricas guardadas permanentemente en '{csv_path}'.")

    test_data.unpersist()
    spark.stop()