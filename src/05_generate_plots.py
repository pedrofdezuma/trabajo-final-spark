"""
Generar gráficas simples e independientes en formato PNG y EPS para la memoria:
1. Matriz de confusión 7x7 del mejor modelo (Logistic Regression).
2. Comparativa de métricas (Accuracy, F1-Score y Weighted Precision).
3. Tiempos de entrenamiento.
4. Tiempos de inferencia.
"""

import os
import csv
import numpy as np
import matplotlib.pyplot as plt
from pyspark.sql import SparkSession
from pyspark.ml.classification import LogisticRegressionModel

# Etiquetas legibles para los ejes
MODEL_ORDER = ["decision_tree", "logistic_regression", "random_forest", "mlp"]
MODEL_LABELS = {
    "decision_tree": "Decision Tree",
    "logistic_regression": "Logistic Reg.",
    "random_forest": "Random Forest",
    "mlp": "MLP",
}
GRADE_LABELS = ["A", "B", "C", "D", "E", "F", "G"]


def save_figure(fig, output_dir, filename):
    """Guarda una figura en formatos PNG (300 dpi) y EPS vectorial."""
    os.makedirs(output_dir, exist_ok=True)
    png_path = os.path.join(output_dir, f"{filename}.png")
    eps_path = os.path.join(output_dir, f"{filename}.eps")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(eps_path, format="eps", bbox_inches="tight")
    plt.close(fig)
    print(f"Guardado: {png_path} y {eps_path}")


def read_latest_by_model(csv_path):
    """Lee un CSV y conserva la última fila registrada para cada modelo."""
    data = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            data[row["modelo"]] = row
    return data


def plot_training_times(train_csv, output_dir):
    """Genera el gráfico de barras de tiempos de entrenamiento."""
    data = read_latest_by_model(train_csv)
    names = [MODEL_LABELS[m] for m in MODEL_ORDER]
    times = [float(data[m]["tiempo_entrenamiento_seg"]) for m in MODEL_ORDER]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(names, times, color="#2b5c8f", width=0.55)

    ax.set_ylabel("Tiempo de entrenamiento (s)")
    ax.set_title("Tiempo de entrenamiento por modelo")
    ax.set_ylim(0, max(times) * 1.15)
    ax.grid(axis="y", linestyle="--", color="#cccccc")
    ax.set_axisbelow(True)

    for bar, val in zip(bars, times):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(times) * 0.02,
            f"{val:.2f} s",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    save_figure(fig, output_dir, "training_times")


def plot_inference_times(eval_csv, output_dir):
    """Genera el gráfico de barras de tiempos de inferencia."""
    data = read_latest_by_model(eval_csv)
    names = [MODEL_LABELS[m] for m in MODEL_ORDER]
    times = [float(data[m]["tiempo_inferencia_seg"]) for m in MODEL_ORDER]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(names, times, color="#3b8c6e", width=0.55)

    ax.set_ylabel("Tiempo de inferencia (s)")
    ax.set_title("Tiempo de inferencia en test por modelo")
    ax.set_ylim(0, max(times) * 1.18)
    ax.grid(axis="y", linestyle="--", color="#cccccc")
    ax.set_axisbelow(True)

    for bar, val in zip(bars, times):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(times) * 0.02,
            f"{val:.2f} s",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    save_figure(fig, output_dir, "inference_times")


def plot_metrics(eval_csv, output_dir):
    """Genera el gráfico de barras agrupadas de Accuracy, F1-Score y Precision."""
    data = read_latest_by_model(eval_csv)
    names = [MODEL_LABELS[m] for m in MODEL_ORDER]
    acc = [float(data[m]["accuracy"]) * 100 for m in MODEL_ORDER]
    f1 = [float(data[m]["f1"]) * 100 for m in MODEL_ORDER]
    prec = [float(data[m]["weighted_precision"]) * 100 for m in MODEL_ORDER]

    x = np.arange(len(names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8, 4.8))
    b1 = ax.bar(x - width, acc, width, label="Accuracy", color="#2b5c8f")
    b2 = ax.bar(x, f1, width, label="F1-Score", color="#d97a29")
    b3 = ax.bar(x + width, prec, width, label="Weighted Precision", color="#3b8c6e")

    ax.set_ylabel("Porcentaje (%)")
    ax.set_title("Comparativa de métricas de clasificación en test")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 60)
    ax.grid(axis="y", linestyle="--", color="#cccccc")
    ax.set_axisbelow(True)
    ax.legend(frameon=True)

    for bars in (b1, b2, b3):
        for bar in bars:
            val = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.8,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    save_figure(fig, output_dir, "metrics_comparison")


def plot_confusion_matrix(model_path, test_path, output_dir):
    """Calcula con Spark la matriz de confusión 7x7 del mejor modelo y la guarda."""
    spark = (
        SparkSession.builder
        .appName("LendingClub-Confusion-Matrix")
        .master("local[4]")
        .config("spark.driver.memory", "4g")
        .getOrCreate()
    )

    test_data = spark.read.parquet(test_path)
    model = LogisticRegressionModel.load(model_path)
    preds = model.transform(test_data).select("label", "prediction")

    # Agregar conteos en Spark para traer solo una tabla 7x7 a Python
    rows = preds.groupBy("label", "prediction").count().collect()
    spark.stop()

    cm = np.zeros((7, 7), dtype=int)
    for r in rows:
        cm[int(r["label"]), int(r["prediction"])] = int(r["count"])

    # Calcular precisión exacta y precisión con tolerancia de +/-1 grado
    total = cm.sum()
    exact_acc = np.trace(cm) / total * 100
    within_one = sum(
        cm[i, j] for i in range(7) for j in range(7) if abs(i - j) <= 1
    ) / total * 100
    print(f"Accuracy exacta (Logistic Regression): {exact_acc:.2f}%")
    print(f"Accuracy con margen +/-1 grado:        {within_one:.2f}%")

    # Normalizar por filas (porcentaje sobre cada clase real)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(cm * 100.0, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)

    fig, ax = plt.subplots(figsize=(6.8, 5.8))
    im = ax.imshow(cm_pct, interpolation="nearest", cmap="Blues", vmin=0, vmax=100)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Porcentaje por clase real (%)")

    ax.set_xticks(np.arange(7))
    ax.set_yticks(np.arange(7))
    ax.set_xticklabels(GRADE_LABELS)
    ax.set_yticklabels(GRADE_LABELS)
    ax.set_xlabel("Grado predicho")
    ax.set_ylabel("Grado real")
    ax.set_title("Matriz de confusión - Logistic Regression (%)")

    # Escribir los valores en cada celda cambiando el color del texto según el fondo
    for i in range(7):
        for j in range(7):
            val = cm_pct[i, j]
            text_color = "white" if val > 50 else "black"
            ax.text(j, i, f"{val:.1f}%", ha="center", va="center", color=text_color, fontsize=8.5)

    save_figure(fig, output_dir, "confusion_matrix_logistic_regression")


if __name__ == "__main__":
    output_dir = "docs/figures"
    plot_training_times("docs/training_times.csv", output_dir)
    plot_inference_times("docs/evaluation_metrics.csv", output_dir)
    plot_metrics("docs/evaluation_metrics.csv", output_dir)
    plot_confusion_matrix("models/logistic_regression", "data/lending_club_test", output_dir)