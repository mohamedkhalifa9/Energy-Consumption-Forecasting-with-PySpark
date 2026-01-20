from pyspark.sql import SparkSession
from pathlib import Path
from features_functions import (
    add_hour_features,
    add_day_features,
    add_month_features,
    add_lag_features
)

def main():
    # Create SparkSession
    spark = SparkSession.builder \
        .appName("Feature Engineering Pipeline") \
        .getOrCreate()
    
    spark.sparkContext.setLogLevel("ERROR")
    
    # Set up paths
    BASE_DIR = Path(__file__).parent.parent.parent
    PROCESSED_DATA = BASE_DIR / "data" / "processed" / "energy_consumption.parquet"
    FEATURES_OUTPUT = BASE_DIR / "data" / "processed" / "energy_consumption_features.parquet"
    
    print("=" * 60)
    print("Feature Engineering Pipeline")
    print("=" * 60)
    
    try:
        # Load processed data
        print(f"\n[1/6] Loading processed data from: {PROCESSED_DATA}")
        df = spark.read.parquet(str(PROCESSED_DATA))
        print(f"Loaded {df.count()} rows, {len(df.columns)} columns")
        print("\nInitial columns:", df.columns)
        
        # Ensure data is sorted by DateTime for lag features
        print(f"\n[2/6] Sorting data by DateTime")
        df = df.orderBy("DateTime")
        
        # Apply cyclical hour features
        print(f"\n[3/6] Applying cyclical hour features")
        print(f"  - Creating hour_sin and hour_cos")
        print(f"  - Dropping 'hour' column")
        df = add_hour_features(df)
        print(f"  ✓ Hour features added. Columns: {len(df.columns)}")
        
        # Apply cyclical day features
        print(f"\n[4/6] Applying cyclical day features")
        print(f"  - Creating dow_sin, dow_cos, and is_weekend")
        print(f"  - Dropping 'day_of_week' column")
        df = add_day_features(df)
        print(f"  ✓ Day features added. Columns: {len(df.columns)}")
        
        # Apply cyclical month features
        print(f"\n[5/6] Applying cyclical month features")
        print(f"  - Creating month_sin and month_cos")
        print(f"  - Dropping 'month' column")
        df = add_month_features(df)
        print(f"  ✓ Month features added. Columns: {len(df.columns)}")
        
        # Apply lag features (must be last, after sorting)
        print(f"\n[6/6] Applying lag features")
        print(f"  - Creating lag_1h, lag_24h, lag_7d")
        df = add_lag_features(df, target_col="Global_active_power")
        print(f"  ✓ Lag features added. Columns: {len(df.columns)}")
        
        # Show final schema
        print("\n" + "=" * 60)
        print("Final Feature-Engineered Dataset")
        print("=" * 60)
        print(f"\nTotal rows: {df.count()}")
        print(f"Total columns: {len(df.columns)}")
        print("\nFinal columns:")
        for i, col in enumerate(df.columns, 1):
            print(f"  {i:2d}. {col}")
        
        print("\nSample data (first 5 rows):")
        df.show(5, truncate=False)
        
        print("\nSchema:")
        df.printSchema()
        
        # Save feature-engineered dataset
        print(f"\n[7/7] Saving feature-engineered data to: {FEATURES_OUTPUT}")
        df.write.parquet(str(FEATURES_OUTPUT), mode="overwrite")
        print(f"  ✓ Saved {df.count()} rows to {FEATURES_OUTPUT}")
        
        print("\n" + "=" * 60)
        print("Feature Engineering Pipeline Complete!")
        print("=" * 60)
        
        
    except Exception as e:
        print(f"\n❌ Error in feature engineering pipeline: {e}")
        raise
    finally:
        spark.stop()

if __name__ == "__main__":
    main()