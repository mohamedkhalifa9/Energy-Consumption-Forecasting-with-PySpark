from pyspark.sql import SparkSession
from pathlib import Path
from extract import extract_data
from transform import transform_data
from load import load_data

def main():
    # Create SparkSession
    spark = SparkSession.builder \
        .appName("Energy Analytics ETL Pipeline") \
        .getOrCreate()
    
    # Set up paths
    BASE_DIR = Path(__file__).parent.parent.parent
    RAW_FILE = BASE_DIR / "data" / "raw" / "household_power_consumption.txt"
    OUTPUT_PATH = BASE_DIR / "data" / "processed" / "energy_consumption.parquet"
    
    print("=" * 50)
    print("Starting ETL Pipeline")
    print("=" * 50)
    
    try:
        # Extract
        print("\n[1/3] EXTRACT")
        df = extract_data(spark, str(RAW_FILE))
        
        # Transform
        print("\n[2/3] TRANSFORM")
        df = transform_data(df)
        
        # Load
        print("\n[3/3] LOAD")
        load_data(df, str(OUTPUT_PATH))
        
        print("\n" + "=" * 50)
        print("ETL Pipeline Complete!")
        print("=" * 50)
        
    except Exception as e:
        print(f"\nError in ETL pipeline: {e}")
        raise
    finally:
        spark.stop()

if __name__ == "__main__":
    main()
