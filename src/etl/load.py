def load_data(df, path):
    print(f"Loading data to: {path}")
    df.write.parquet(path , mode="overwrite")
    print(f"Loaded {df.count()} rows to {path}")
    return df