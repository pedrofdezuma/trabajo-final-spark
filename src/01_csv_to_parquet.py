"""
Transformar los datos CSV originales a formato Parquet para
optimizar el rendimiento y la escalabilidad.
"""

from pyspark.sql import SparkSession

if __name__ == '__main__':
    
    spark_session= (SparkSession
                    .builder
                    .master("local[8]")
                    .getOrCreate()
                    )
    

    raw_data=spark_session.read.csv("data/accepted_2007_to_2018Q4.csv",header= True,inferSchema=True,multiLine=True,escape='"' )
    
    
    raw_data.write.mode("overwrite").parquet("data/lending_club")
    
    print("Guardado los datos en formato parquet.")
    
    spark_session.stop()