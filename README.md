# Energy Consumption Forecasting with PySpark

A comprehensive machine learning project for forecasting household energy consumption using Apache Spark/PySpark. This project demonstrates end-to-end ML pipeline development from data extraction to model evaluation, built to showcase skills relevant to ML Engineering roles.

## 📋 Project Overview

This project implements a complete ML pipeline for predicting household energy consumption using time-series data. The pipeline includes:

- **ETL Pipeline**: Extract, transform, and load raw energy consumption data
- **Feature Engineering**: Create cyclical time features and lag features for time-series modeling
- **Model Training**: Train multiple regression models (Linear Regression, Random Forest, GBT)
- **Model Evaluation**: Comprehensive evaluation with multiple metrics and overfitting detection

### Dataset

The project uses the [Individual Household Electric Power Consumption Dataset](https://archive.ics.uci.edu/ml/datasets/individual+household+electric+power+consumption) containing:
- **2+ million records** of minute-level energy consumption
- **4 years** of data (2007-2010)
- **9 features**: Date, Time, Global active/reactive power, Voltage, Intensity, and 3 sub-metering measurements

## 🏗️ Project Structure

```
energy_consumption_pyspark/
├── data/
│   ├── raw/                          # Raw data files
│   │   └── household_power_consumption.txt
│   └── processed/                    # Processed Parquet files
│       ├── energy_consumption.parquet
│       └── energy_consumption_features.parquet
├── models/                           # Trained model artifacts
│   ├── linear_regression/
│   ├── random_forest/
│   └── gbt/
├── notebooks/                        # Jupyter notebooks
│   └── 01_exploratory_data_analysis.ipynb
├── reports/                          # Evaluation results
│   └── model_evaluation_results.csv
└── src/
    ├── etl/                          # ETL pipeline
    │   ├── extract.py
    │   ├── transform.py
    │   ├── load.py
    │   └── run_etl.py
    ├── features/                     # Feature engineering
    │   ├── features_functions.py
    │   └── run_feature_engineering.py
    └── models/                       # Model training & evaluation
        ├── model_utils.py
        ├── train_model.py
        └── evaluate_model.py
```

## 🚀 Getting Started

### Prerequisites

- **Python 3.8+**
- **Apache Spark 3.x** (with PySpark)
- **Java 8+** (required for Spark)

### Installation

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd energy_consumption_pyspark
   ```

2. **Create and activate virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download the dataset**
   - Download from [UCI ML Repository](https://archive.ics.uci.edu/ml/datasets/individual+household+electric+power+consumption)
   - Place `household_power_consumption.txt` in `data/raw/`

5. **Set up Spark**
   - Install Apache Spark and set `SPARK_HOME` environment variable
   - Or use PySpark which includes Spark dependencies

## 📊 Usage

### 1. Exploratory Data Analysis

Start by exploring the raw data in the Jupyter notebook:

```bash
jupyter notebook notebooks/01_exploratory_data_analysis.ipynb
```

### 2. Run ETL Pipeline

Extract, transform, and load the raw data:

```bash
cd src/etl
python run_etl.py
```

This will:
- Extract data from `data/raw/household_power_consumption.txt`
- Transform: handle missing values, combine Date/Time, extract time features
- Load: save processed data as Parquet to `data/processed/energy_consumption.parquet`

### 3. Feature Engineering

Create advanced features for modeling:

```bash
cd src/features
python run_feature_engineering.py
```

This creates:
- **Cyclical time features**: `hour_sin/cos`, `dow_sin/cos`, `month_sin/cos`
- **Lag features**: `lag_1h`, `lag_24h`, `lag_7d`
- **Weekend indicator**: `is_weekend`

### 4. Train Models

Train multiple regression models:

```bash
cd src/models
python train_model.py
```

This trains:
- **Linear Regression**: Baseline model
- **Random Forest**: 100 trees, max depth 10
- **Gradient Boosting Trees**: 100 trees, max depth 10

### 5. Evaluate Models

Evaluate all models on training and test sets:

```bash
cd src/models
python evaluate_model.py
```

Results are saved to `reports/model_evaluation_results.csv` with metrics:
- **RMSE** (Root Mean Squared Error)
- **MAE** (Mean Absolute Error)
- **R²** (Coefficient of Determination)
- **MAPE** (Mean Absolute Percentage Error)

## 📈 Model Performance

| Model | Test RMSE (kW) | Test MAE (kW) | Test R² | Test MAPE (%) |
|-------|----------------|---------------|---------|---------------|
| Linear Regression | 0.0389 | 0.0241 | 0.9981 | 3.81 |
| Random Forest | 0.0887 | 0.0353 | 0.9902 | 3.66 |
| GBT | 0.0857 | 0.0335 | 0.9908 | 3.39 |

**Best Model**: Linear Regression achieves the lowest RMSE and highest R², indicating excellent performance for this time-series forecasting task.

## 🔧 Technical Details

### Feature Engineering

1. **Cyclical Time Features**
   - Convert hour, day-of-week, and month to sine/cosine transformations
   - Preserves cyclical nature (e.g., hour 23 is close to hour 0)
   - Formula: `sin(2π * value / max_value)`, `cos(2π * value / max_value)`

2. **Lag Features**
   - `lag_1h`: Previous hour's consumption
   - `lag_24h`: Same hour yesterday
   - `lag_7d`: Same hour last week (168 hours)

3. **Time-Series Split**
   - 80/20 train-test split (chronological)
   - Prevents data leakage by maintaining temporal order

### Model Architecture

- **Linear Regression**: Baseline model, fast training
- **Random Forest**: Ensemble of 100 decision trees
- **Gradient Boosting Trees**: Sequential ensemble, 100 trees

All models use PySpark ML for distributed training on large datasets.

## 🛠️ Technologies Used

- **Apache Spark / PySpark**: Distributed data processing and ML
- **Python 3.13**: Programming language
- **Jupyter Notebooks**: Data exploration and visualization
- **Pandas / NumPy**: Data manipulation (EDA)
- **Matplotlib / Seaborn**: Data visualization

## 📝 Key Learnings & Skills Demonstrated

This project demonstrates:

- ✅ **ETL Pipeline Development**: Extract, transform, load with PySpark
- ✅ **Feature Engineering**: Time-series feature creation (cyclical, lag features)
- ✅ **ML Model Training**: Multiple algorithms with PySpark ML
- ✅ **Model Evaluation**: Comprehensive metrics and overfitting detection
- ✅ **Time-Series Analysis**: Proper train-test splitting and feature engineering
- ✅ **Big Data Processing**: Handling 2M+ records with distributed computing
- ✅ **Production-Ready Code**: Modular, maintainable, well-documented

## 🔮 Future Enhancements

- [ ] Hyperparameter tuning with CrossValidator
- [ ] Model deployment with MLflow
- [ ] Real-time prediction API
- [ ] Integration with Databricks
- [ ] CI/CD pipeline setup
- [ ] Docker containerization
- [ ] Additional features (rolling statistics, seasonality)

## 📄 License

This project is for educational purposes. The dataset is from the UCI Machine Learning Repository.

## 👤 Author

Mohamed Khalifa

## 🙏 Acknowledgments

- UCI Machine Learning Repository for the dataset
- Apache Spark community for excellent documentation
