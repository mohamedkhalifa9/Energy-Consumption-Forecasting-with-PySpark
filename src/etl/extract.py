from pyspark.sql import SparkSession



def extract_data(spark, path):
    print(f"Extracting data from: {path}")
    df= spark.read.csv(path, header=True, inferSchema=True, sep=';', nullValue='?') 
    df.show(5)
    print(f"Extracted {df.count()} rows, {len(df.columns)} columns")
    return df

