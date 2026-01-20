from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.regression import (
    LinearRegressionModel,
    RandomForestRegressionModel,
    GBTRegressionModel
)
from pathlib import Path
from model_utils import split_time_series, prepare_features

def calculate_mape(predictions):
    """
    Calculate Mean Absolute Percentage Error (MAPE).
    PySpark ML doesn't have MAPE built-in, so we calculate it manually.
    
    Args:
        predictions: DataFrame with 'label' and 'prediction' columns
    
    Returns:
        MAPE value (percentage)
    """
    mape_df = predictions.withColumn(
        "ape",
        F.abs((F.col("label") - F.col("prediction")) / F.col("label")) * 100
    )
    mape = mape_df.agg(F.avg("ape")).collect()[0][0]
    return mape

def evaluate_model_on_data(model, data_df, data_name):
    """
    Evaluate a model on a dataset and return all metrics.
    
    Args:
        model: Trained model
        data_df: DataFrame with 'features' and 'label' columns
        data_name: Name of dataset (e.g., "Train", "Test")
    
    Returns:
        Dictionary of metrics
    """
    # Generate predictions
    predictions = model.transform(data_df)
    
    # Create evaluators for each metric
    evaluator_rmse = RegressionEvaluator(
        labelCol="label",
        predictionCol="prediction",
        metricName="rmse"
    )
    
    evaluator_mae = RegressionEvaluator(
        labelCol="label",
        predictionCol="prediction",
        metricName="mae"
    )
    
    evaluator_r2 = RegressionEvaluator(
        labelCol="label",
        predictionCol="prediction",
        metricName="r2"
    )
    
    # Calculate metrics
    rmse = evaluator_rmse.evaluate(predictions)
    mae = evaluator_mae.evaluate(predictions)
    r2 = evaluator_r2.evaluate(predictions)
    mape = calculate_mape(predictions)
    
    metrics = {
        "dataset": data_name,
        "RMSE": rmse,
        "MAE": mae,
        "R²": r2,
        "MAPE": mape
    }
    
    return metrics, predictions

def evaluate_all_models(train_prepared, test_prepared, models_dir):
    """
    Evaluate all trained models on both train and test data.
    
    Args:
        train_prepared: Training DataFrame with features and label
        test_prepared: Test DataFrame with features and label
        models_dir: Directory where models are saved
    
    Returns:
        List of evaluation results for all models
    """
    models_config = [
        ("Linear Regression", LinearRegressionModel, "linear_regression"),
        ("Random Forest", RandomForestRegressionModel, "random_forest"),
        ("GBT", GBTRegressionModel, "gbt")
    ]
    
    all_results = []
    
    print("\n" + "=" * 80)
    print("MODEL EVALUATION")
    print("=" * 80)
    
    for model_name, model_class, model_path in models_config:
        print(f"\n{'='*80}")
        print(f"Evaluating: {model_name}")
        print(f"{'='*80}")
        
        try:
            # Load model
            model = model_class.load(str(models_dir / model_path))
            
            # Evaluate on training data
            print(f"\n[Training Set]")
            train_metrics, train_predictions = evaluate_model_on_data(
                model, train_prepared, "Train"
            )
            print(f"  RMSE: {train_metrics['RMSE']:.4f} kW")
            print(f"  MAE:  {train_metrics['MAE']:.4f} kW")
            print(f"  R²:   {train_metrics['R²']:.4f}")
            print(f"  MAPE: {train_metrics['MAPE']:.2f}%")
            
            # Evaluate on test data
            print(f"\n[Test Set]")
            test_metrics, test_predictions = evaluate_model_on_data(
                model, test_prepared, "Test"
            )
            print(f"  RMSE: {test_metrics['RMSE']:.4f} kW")
            print(f"  MAE:  {test_metrics['MAE']:.4f} kW")
            print(f"  R²:   {test_metrics['R²']:.4f}")
            print(f"  MAPE: {test_metrics['MAPE']:.2f}%")
            
            # Store results
            all_results.append({
                "model": model_name,
                "train": train_metrics,
                "test": test_metrics
            })
            
        except Exception as e:
            print(f"  ❌ Error loading/evaluating {model_name}: {e}")
            continue
    
    return all_results

def save_results_to_csv(all_results, output_path):
    """
    Save evaluation results to CSV file.
    
    Args:
        all_results: List of evaluation results
        output_path: Path to save CSV file
    """
    import csv
    
    # Prepare data for CSV
    csv_rows = []
    
    for result in all_results:
        model_name = result["model"]
        train = result["train"]
        test = result["test"]
        
        # Calculate differences
        rmse_diff = train['RMSE'] - test['RMSE']
        mae_diff = train['MAE'] - test['MAE']
        r2_diff = train['R²'] - test['R²']
        mape_diff = train['MAPE'] - test['MAPE']
        
        # Add rows for each metric
        csv_rows.append({
            'Model': model_name,
            'Metric': 'RMSE (kW)',
            'Train': f"{train['RMSE']:.4f}",
            'Test': f"{test['RMSE']:.4f}",
            'Difference': f"{rmse_diff:.4f}"
        })
        csv_rows.append({
            'Model': model_name,
            'Metric': 'MAE (kW)',
            'Train': f"{train['MAE']:.4f}",
            'Test': f"{test['MAE']:.4f}",
            'Difference': f"{mae_diff:.4f}"
        })
        csv_rows.append({
            'Model': model_name,
            'Metric': 'R²',
            'Train': f"{train['R²']:.4f}",
            'Test': f"{test['R²']:.4f}",
            'Difference': f"{r2_diff:.4f}"
        })
        csv_rows.append({
            'Model': model_name,
            'Metric': 'MAPE (%)',
            'Train': f"{train['MAPE']:.2f}",
            'Test': f"{test['MAPE']:.2f}",
            'Difference': f"{mape_diff:.2f}"
        })
    
    # Write to CSV
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', newline='') as csvfile:
        fieldnames = ['Model', 'Metric', 'Train', 'Test', 'Difference']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        
        writer.writeheader()
        writer.writerows(csv_rows)
    
    print(f"\n✓ Results saved to: {output_path}")

def main():
    # Create SparkSession
    spark = SparkSession.builder \
        .appName("Model Evaluation") \
        .getOrCreate()
    
    spark.sparkContext.setLogLevel("ERROR")
    
    # Set up paths
    BASE_DIR = Path(__file__).parent.parent.parent
    FEATURES_DATA = BASE_DIR / "data" / "processed" / "energy_consumption_features.parquet"
    MODELS_DIR = BASE_DIR / "models"
    
    print("=" * 80)
    print("Model Evaluation Pipeline")
    print("=" * 80)
    
    try:
        # 1. Load feature-engineered data
        print(f"\n[1/4] Loading data from: {FEATURES_DATA}")
        df = spark.read.parquet(str(FEATURES_DATA))
        print(f"Loaded {df.count()} rows")
        
        # 2. Split into train/test (same split as training)
        print(f"\n[2/4] Splitting data into train/test")
        train_df, test_df = split_time_series(df, train_ratio=0.8)
        print(f"Training: {train_df.count()} rows")
        print(f"Testing: {test_df.count()} rows")
        
        # 3. Prepare features
        print(f"\n[3/4] Preparing features")
        train_prepared = prepare_features(train_df)
        test_prepared = prepare_features(test_df)
        print(f"Training features prepared: {train_prepared.count()} rows")
        print(f"Test features prepared: {test_prepared.count()} rows")
        
        # 4. Evaluate all models
        print(f"\n[4/4] Evaluating models")
        all_results = evaluate_all_models(train_prepared, test_prepared, MODELS_DIR)
        
        # 5. Save results to CSV
        RESULTS_DIR = BASE_DIR / "reports"
        csv_path = RESULTS_DIR / "model_evaluation_results.csv"
        save_results_to_csv(all_results, csv_path)
        
        print("\n" + "=" * 80)
        print("Evaluation Complete!")
        print("=" * 80)
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        raise
    finally:
        spark.stop()

if __name__ == "__main__":
    main()
