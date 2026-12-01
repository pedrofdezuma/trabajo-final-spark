from pyspark.ml.classification import (
    LogisticRegression,
    DecisionTreeClassifier,
    RandomForestClassifier,
    MultilayerPerceptronClassifier
)
from pyspark.sql import SparkSession
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark import StorageLevel

import time
import os
import csv
from datetime import datetime


def train_and_save_model(model_name, train_data, output_dir="models", seed=1234):
    if model_name == "decision_tree":
        clf = DecisionTreeClassifier(
            featuresCol="features", labelCol="label", maxDepth=10, maxBins=64, seed=seed
        )
    elif model_name == "logistic_regression":
        clf = LogisticRegression(
            featuresCol="features", labelCol="label", family="multinomial", maxIter=50, regParam=0.01
        )
    elif model_name == "random_forest":
        clf = RandomForestClassifier(
            featuresCol="features", labelCol="label", numTrees=50, maxDepth=10, maxBins=64, seed=seed
        )
    elif model_name == "mlp":
        input_dim = train_data.first()["features"].size
        layers = [input_dim, 64, 32, 7]
        clf = MultilayerPerceptronClassifier(
            featuresCol="features", labelCol="label", layers=layers, maxIter=50, blockSize=128, seed=seed
        )
    else:
        raise ValueError(f"Modelo no reconocido: {model_name}")

    print(f"\nEntrenando {model_name}...")
    start = time.time()
    model = clf.fit(train_data)
    elapsed = round(time.time() - start, 2)

    save_path = f"{output_dir}/{model_name}"
    model.write().overwrite().save(save_path)
    print(f"{model_name} entrenado en {elapsed}s y guardado en '{save_path}'.")

    return elapsed


def prepare_data(df, seed=1234):
    """Preprocesa los datos al estilo libsvm (label y features) y los divide en train y test."""
    # Eliminar filas con valores nulos (sin shuffle pesado de dropDuplicates)
    clean_df = df.dropna()

    cat_cols = [
        "home_ownership", "verification_status", "purpose",
        "addr_state", "initial_list_status", "application_type",
    ]

    label_indexer = StringIndexer(
        inputCol="grade",
        outputCol="label",
        stringOrderType="alphabetAsc",
    )
    indexed_df = label_indexer.fit(clean_df).transform(clean_df)

    for col_name in cat_cols:
        indexer = StringIndexer(inputCol=col_name, outputCol=f"{col_name}_idx")
        indexed_df = indexer.fit(indexed_df).transform(indexed_df)

    excluded = ["grade", "label"] + cat_cols
    feature_cols = [c for c in indexed_df.columns if c not in excluded]

    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
    libsvm_df = assembler.transform(indexed_df).select("label", "features")

    train_data, test_data = libsvm_df.randomSplit([0.7, 0.3], seed=seed)

    return train_data, test_data


if __name__ == "__main__":
    spark = (
        SparkSession.builder
        .master("local[4]")  # 4 hilos reduce a la mitad la memoria concurrente de la JVM
        .config("spark.driver.memory", "4g")
        .getOrCreate()
    )

    # Si ya existen train y test preparados en disco, se cargan directamente
    if not os.path.exists("data/lending_club_train") or not os.path.exists("data/lending_club_test"):
        print("Preparando datos y guardando particiones train/test...")
        t0 = time.time()
        df = spark.read.parquet("data/lending_club_clean")
        train_data, test_data = prepare_data(df)

        train_data.write.mode("overwrite").parquet("data/lending_club_train")
        test_data.write.mode("overwrite").parquet("data/lending_club_test")
        print(f"Datos preparados y guardados en {round(time.time() - t0, 2)}s.")

    train_ready = spark.read.parquet("data/lending_club_train").persist(StorageLevel.MEMORY_AND_DISK)
    num_train_rows = train_ready.count()
    print(f"Filas de entrenamiento listas: {num_train_rows}")

    run_log = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "train_rows": num_train_rows,
        "models_sec": {},
    }

    models_to_train = [
        "decision_tree",
        "logistic_regression",
        "random_forest",
        "mlp",
    ]
    for name in models_to_train:
        elapsed = train_and_save_model(name, train_ready, output_dir="models")
        run_log["models_sec"][name] = elapsed

    os.makedirs("docs", exist_ok=True)
    csv_path = "docs/training_times.csv"
    file_exists = os.path.exists(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["timestamp", "train_rows", "modelo", "tiempo_entrenamiento_seg"])
        for model_name, sec in run_log["models_sec"].items():
            writer.writerow([run_log["timestamp"], num_train_rows, model_name, sec])

    print(f"\nTiempos guardados permanentemente en '{csv_path}'.")

    train_ready.unpersist()
    spark.stop()