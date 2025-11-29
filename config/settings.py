# config/settings.py
import os
from pyspark.conf import SparkConf

class Config:
    """Local configuration for Energy Forecasting Platform"""

    # Spark Configuration
    SPARK_APP_NAME = "EnergyConsumptionForecasting"
    SPARK_MASTER = "local[*]"
    SPARK_EXECUTOR_MEMORY = "4g"
    SPARK_DRIVER_MEMORY = "2g"

    # Storage Configuration (local folders instead of HDFS)
    DATA_PATH = os.path.join(os.getcwd(), "data")  # folder for CSV files
    MODELS_PATH = os.path.join(os.getcwd(), "models")
    CHECKPOINT_PATH = os.path.join(os.getcwd(), "checkpoints")

    # Model Configuration
    SEQUENCE_LENGTH = 24  # 24 hours sequence for LSTM
    PREDICTION_HORIZON = 6  # Predict next 6 hours
    TRAINING_INTERVAL_HOURS = 24

    # Feature Configuration
    NUMERIC_FEATURES = [
        'energy_consumption', 'temperature', 'humidity', 'wind_speed',
        'cloud_cover', 'air_pressure'
    ]

    CATEGORICAL_FEATURES = [
        'hour', 'day_of_week', 'month', 'is_weekend', 'is_holiday',
        'season'
    ]

    LAG_FEATURES = [1, 2, 3, 6, 12, 24]  # Lag hours

    @classmethod
    def get_spark_conf(cls):
        """Return Spark configuration for local mode"""
        return SparkConf() \
            .setAppName(cls.SPARK_APP_NAME) \
            .setMaster(cls.SPARK_MASTER) \
            .set("spark.executor.memory", cls.SPARK_EXECUTOR_MEMORY) \
            .set("spark.driver.memory", cls.SPARK_DRIVER_MEMORY) \
            .set("spark.sql.execution.arrow.pyspark.enabled", "true")
