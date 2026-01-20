from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.sql.types import IntegerType

def add_hour_features(df):
    """
    Add cyclical encoding for hour using sin and cos.
    Drops the original 'hour' column after creating cyclical features.
    
    Args:
        df: Input DataFrame with 'hour' column
    
    Returns:
        DataFrame with hour_sin and hour_cos, without 'hour' column
    """
    # Cyclical encoding for hour (0-23)
    df = df.withColumn("hour_sin", F.sin(2 * F.pi() * F.col("hour") / 24))
    df = df.withColumn("hour_cos", F.cos(2 * F.pi() * F.col("hour") / 24))
    
    # Drop original hour column
    df = df.drop("hour")
    
    return df


def add_day_features(df):
    """
    Add cyclical encoding for day_of_week using sin and cos.
    Drops the original 'day_of_week' column after creating cyclical features.
    
    Args:
        df: Input DataFrame with 'day_of_week' column (1=Sunday, 7=Saturday)
    
    Returns:
        DataFrame with dow_sin and dow_cos, without 'day_of_week' column
    """
    # Cyclical encoding for day of week (1-7)
    df = df.withColumn("dow_sin", F.sin(2 * F.pi() * F.col("day_of_week") / 7))
    df = df.withColumn("dow_cos", F.cos(2 * F.pi() * F.col("day_of_week") / 7))
    df = df.withColumn("is_weekend", F.when(F.col("day_of_week") == 1, 1).when(F.col("day_of_week") == 7, 1).otherwise(0))
    # Drop original day_of_week column
    df = df.drop("day_of_week")
    
    return df


def add_month_features(df):
    """
    Add cyclical encoding for month using sin and cos.
    Drops the original 'month' column after creating cyclical features.
    
    Args:
        df: Input DataFrame with 'month' column (1-12)
    
    Returns:
        DataFrame with month_sin and month_cos, without 'month' column
    """
    # Cyclical encoding for month (1-12)
    df = df.withColumn("month_sin", F.sin(2 * F.pi() * F.col("month") / 12))
    df = df.withColumn("month_cos", F.cos(2 * F.pi() * F.col("month") / 12))
    
    # Drop original month column
    df = df.drop("month")
    
    return df


def add_lag_features(df, target_col="Global_active_power"):
    """
    Add lag features (previous values) for time-series forecasting.
    
    Args:
        df: Input DataFrame with DateTime column (must be sorted)
        target_col: Column to create lags for (default: Global_active_power)
    
    Returns:
        DataFrame with lag features added
    """
    # Ensure DataFrame is sorted by DateTime
    
    
    # Define window specification ordered by DateTime
    window_spec = Window.orderBy("DateTime")
    
    # Lag 1 hour (previous hour's consumption)
    df = df.withColumn("lag_1h", F.lag(target_col, 1).over(window_spec))
    
    # Lag 24 hours (same hour yesterday)
    df = df.withColumn("lag_24h", F.lag(target_col, 24).over(window_spec))
    
    # Lag 168 hours (same hour 7 days ago)
    df = df.withColumn("lag_7d", F.lag(target_col, 168).over(window_spec))
    
    return df
