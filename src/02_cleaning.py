"""
Limpiar los datos de Lending Club, eliminar data leakage,
transformar variables y guardar el resultado en Parquet listo para MLlib.
"""

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType

if __name__ == '__main__':
    spark_session = (
        SparkSession.builder
        .appName("LendingClub-Cleaning")
        .master("local[8]")
        .getOrCreate()
    )

    # Cargar los datos guardados en formato parquet del paso anterior
    df = spark_session.read.parquet("data/lending_club")
    
    #Resgitar el número de filas y columnas iniciales
    initial_rows = df.count()
    initial_cols = len(df.columns)

    # Eliminar las columnas que no tenga una etiqueta correcta, aunque no debería haber ninguna
    df = df.filter(F.col("grade").isin(["A", "B", "C", "D", "E", "F", "G"]))

    # Eliminar las columnas indeseadas o no necesarias
    explicit_drop = [
        # Target leakage
        "sub_grade", "int_rate", "installment",
        # Post-origination / future variables
        "loan_status", "out_prncp", "out_prncp_inv", "total_pymnt", "total_pymnt_inv",
        "total_rec_prncp", "total_rec_int", "total_rec_late_fee", "recoveries",
        "collection_recovery_fee", "last_pymnt_d", "last_pymnt_amnt", "next_pymnt_d",
        "last_credit_pull_d", "last_fico_range_high", "last_fico_range_low",
        "pymnt_plan", "deferral_term", "payment_plan_start_date",
        "orig_projected_additional_accrued_interest",
        # IDs, constants, noisy text, and redundancies
        "id", "member_id", "url", "policy_code", "emp_title", "desc", "title",
        "funded_amnt", "funded_amnt_inv", "zip_code", "disbursement_method",
        "annual_inc_joint", "dti_joint", "verification_status_joint", "revol_bal_joint",
    ]

    prefix_drop = [
        c for c in df.columns
        if c.startswith(("mths_since_", "sec_app_", "hardship_", "settlement_", "debt_settlement_"))
    ]

    cols_to_drop = [c for c in set(explicit_drop + prefix_drop) if c in df.columns]
    df = df.drop(*cols_to_drop)
    
    """
    Transformación y creación de variables numéricas. 
    El objetivo principal es optimizar el número de columnas con el que se va a entrenar los modelos y pasar de pares de columnas de texto a una única columna numérica.
        - Agregación de variables redundantes (media del rango FICO).
        -Extracción numérica desde cadenas de texto (plazo y antigüedad laboral).
        - Cálculo de intervalos temporales a partir de fechas.
    """
    
    df = (
        df
        .withColumn("fico_avg", (F.col("fico_range_low") + F.col("fico_range_high")) / 2.0)
        .drop("fico_range_low", "fico_range_high")
        .withColumn("term_months", F.regexp_extract(F.col("term"), r"(\d+)", 1).cast(IntegerType()))
        .drop("term")
        .withColumn(
            "emp_length_years",
            F.when(F.col("emp_length").contains("< 1"), 0)
             .otherwise(F.regexp_extract(F.col("emp_length"), r"(\d+)", 1).cast(IntegerType()))
        )
        .drop("emp_length")
        .withColumn("issue_date", F.to_date(F.col("issue_d"), "MMM-yyyy"))
        .withColumn("earliest_cr_date", F.to_date(F.col("earliest_cr_line"), "MMM-yyyy"))
        .withColumn(
            "credit_history_years",
            F.round(F.months_between(F.col("issue_date"), F.col("earliest_cr_date")) / 12.0, 2)
        )
        .drop("issue_d", "earliest_cr_line", "issue_date", "earliest_cr_date")
    )

    total_rows = df.count()
    null_counts = df.select([
        F.count(F.when(F.col(c).isNull(), c)).alias(c) for c in df.columns
    ]).collect()[0].asDict()

    sparse_cols = [c for c, nulls in null_counts.items() if (nulls / total_rows) > 0.50]
    df = df.drop(*sparse_cols)

    # Print summary metrics for the PDF report
    print(f"Filas: {initial_rows} -> {total_rows}")
    print(f"Columnas: {initial_cols} -> {len(df.columns)} (eliminadas {len(sparse_cols)} columnas con >50% nulos)")
    
    df.printSchema()
    df.show(truncate=False)

    # Save clean dataset for MLlib
    df.write.mode("overwrite").parquet("data/lending_club_clean")
    print("Dataset limpio guardado en data/lending_club_clean")

    spark_session.stop()