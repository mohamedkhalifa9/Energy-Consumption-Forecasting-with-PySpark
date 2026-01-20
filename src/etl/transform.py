from pyspark.sql import functions as F
from pyspark.sql.types import StringType

def transform_data(df):
    print(f"Transforming data: {df.count()} rows")
    
    # Drop missing values
    df = df.dropna()
    print(f"After dropping missing: {df.count()} rows")

    numeric_cols = [
        "Global_active_power",
        "Global_reactive_power", 
        "Voltage",
        "Global_intensity",
        "Sub_metering_1",
        "Sub_metering_2",
        "Sub_metering_3"
    ]
    
    for col in numeric_cols:
        df = df.withColumn(col, F.col(col).cast("double"))
    
    
    
    if str(df.schema["Time"].dataType) != "StringType":
        
        df = df.withColumn("Time", F.date_format(F.col("Time"), "HH:mm:ss"))
    
    # Combine Date and Time as strings, then convert to timestamp
    df = df.withColumn("DateTime", F.concat(F.col("Date"), F.lit(" "), F.col("Time")))
    
    # Convert to timestamp with correct format
    # Use 'd/M/yyyy' instead of 'dd/MM/yyyy' to handle single-digit days/months
    df = df.withColumn("DateTime", F.to_timestamp(df["DateTime"], "d/M/yyyy HH:mm:ss"))
    
    # Check for null datetimes (conversion failures)
    null_count = df.filter(F.col("DateTime").isNull()).count()
    if null_count > 0:
        print(f"WARNING: {null_count} rows have null DateTime after conversion!")
        # Drop rows with null datetime
        df = df.filter(F.col("DateTime").isNotNull())
        print(f"After filtering null DateTime: {df.count()} rows")
    
    # Drop original Date and Time columns
    df = df.drop("Date", "Time")
    
    # Extract time features from DateTime
    df = df.withColumn("year", F.year("DateTime")) \
           .withColumn("month", F.month("DateTime")) \
           .withColumn("day", F.dayofmonth("DateTime")) \
           .withColumn("hour", F.hour("DateTime")) \
           .withColumn("day_of_week", F.dayofweek("DateTime"))

    print(f"Transformation complete: {df.count()} rows")
    print("\nSample data:")
    df.show(5)
    print("\nSchema:")
    df.printSchema()
    return df

