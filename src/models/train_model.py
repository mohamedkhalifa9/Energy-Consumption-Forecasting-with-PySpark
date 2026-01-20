from pyspark.ml.regression import LinearRegression, RandomForestRegressor, GBTRegressor
from pathlib import Path
from pyspark.sql import SparkSession
from pathlib import Path
from model_utils import split_time_series, prepare_features

def train_linear_regression(train_df, model_path="models/linear_regression"):
    """
    Train Linear Regression model.
    
    Args:
        train_df: Training DataFrame with 'features' and 'label' columns
        model_path: Path to save the model
    
    Returns:
        Trained LinearRegression model
    """
    # Create model
    lr = LinearRegression(
        featuresCol="features",
        labelCol="label"
    )
    
    # Train model
    model = lr.fit(train_df)
    
    # Save model
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    model.write().overwrite().save(model_path)
    
    print(f"✓ Linear Regression trained and saved to {model_path}")
    return model

def train_random_forest(train_df, model_path="models/random_forest"):
    """
    Train Random Forest model.
    """
    rf = RandomForestRegressor(
        featuresCol="features",
        labelCol="label",
        numTrees=100,  # Number of trees
        maxDepth=10    # Maximum depth of trees
    )
    
    model = rf.fit(train_df)
    
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    model.write().overwrite().save(model_path)
    
    print(f"✓ Random Forest trained and saved to {model_path}")
    return model

def train_gbt(train_df, model_path="models/gbt"):
    """
    Train Gradient Boosting Trees model.
    """
    gbt = GBTRegressor(
        featuresCol="features",
        labelCol="label",
        maxIter=100,    # Number of boosting iterations
        maxDepth=5      # Maximum depth of trees
    )
    
    model = gbt.fit(train_df)
    
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    model.write().overwrite().save(model_path)
    
    print(f"✓ GBT trained and saved to {model_path}")
    return model




def main():
    # Create SparkSession
    spark = SparkSession.builder \
        .appName("Model Training") \
        .getOrCreate()
    
    spark.sparkContext.setLogLevel("ERROR")
    
    # Set up paths
    BASE_DIR = Path(__file__).parent.parent.parent
    FEATURES_DATA = BASE_DIR / "data" / "processed" / "energy_consumption_features.parquet"
    MODELS_DIR = BASE_DIR / "models"
    
    print("=" * 60)
    print("Model Training Pipeline")
    print("=" * 60)
    
    try:
        # 1. Load feature-engineered data
        print(f"\n[1/5] Loading data from: {FEATURES_DATA}")
        df = spark.read.parquet(str(FEATURES_DATA))
        print(f"Loaded {df.count()} rows")
        
        # 2. Split into train/test
        print(f"\n[2/5] Splitting data into train/test")
        train_df, test_df = split_time_series(df, train_ratio=0.8)
        print(f"Training: {train_df.count()} rows")
        print(f"Testing: {test_df.count()} rows")
        
        # 3. Prepare features
        print(f"\n[3/5] Preparing features")
        train_prepared = prepare_features(train_df)
        test_prepared = prepare_features(test_df)
        print(f"Training features prepared: {train_prepared.count()} rows")
        print(f"Test features prepared: {test_prepared.count()} rows")
        
        # 4. Train models
        print(f"\n[4/5] Training models")
        
        
        lr_model = train_linear_regression(train_prepared, str(MODELS_DIR / "linear_regression"))
        rf_model = train_random_forest(train_prepared, str(MODELS_DIR / "random_forest"))
        gbt_model = train_gbt(train_prepared, str(MODELS_DIR / "gbt"))
        
        print(f"\n[5/5] All models trained and saved!")
        print(f"Models saved to: {MODELS_DIR}")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        raise
    finally:
        spark.stop()

if __name__ == "__main__":
    main()