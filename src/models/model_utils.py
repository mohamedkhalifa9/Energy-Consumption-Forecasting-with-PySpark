from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.ml.feature import VectorAssembler

def split_time_series(df, train_ratio=0.8):
    """
    Split DataFrame by DateTime (time-series aware split).
    
    Args:
        df: Input DataFrame with DateTime column (must be sorted)
        train_ratio: Proportion of data for training (default: 0.8)
    
    Returns:
        train_df, test_df: Training and testing DataFrames
    """
    # Ensure data is sorted by DateTime
    df = df.orderBy("DateTime")
    
    # Get total count
    total_count = df.count()
    train_count = int(total_count * train_ratio)
    
    # Split: first train_ratio% for training, rest for testing
    train_df = df.limit(train_count)
    test_df = df.subtract(train_df)
    
    return train_df, test_df

def prepare_features(df, target_col="Global_active_power"):
    """
    Prepare features and target for ML model.
    
    Args:
        df: Input DataFrame with feature columns
        target_col: Name of target column to predict
    
    Returns:
        DataFrame with 'features' vector column and 'label' column
    """
    # Drop rows with null values in lag features (first rows have no previous values)
    df = df.dropna(subset=["lag_1h", "lag_24h", "lag_7d"])
    
    # Define feature columns (exclude DateTime, target, and other non-feature columns)
    exclude_cols = ["DateTime", target_col, "year", "day"]
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    # Create feature vector using VectorAssembler
    assembler = VectorAssembler(
        inputCols=feature_cols,
        outputCol="features"
    )
    
    # Transform DataFrame
    df_features = assembler.transform(df)
    
    # Rename target column to 'label' (PySpark ML convention)
    df_features = df_features.withColumnRenamed(target_col, "label")
    
    # Select only features and label columns
    df_final = df_features.select("features", "label")
    
    return df_final