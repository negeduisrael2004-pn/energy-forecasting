import pandas as pd
import numpy as np
from pyspark.sql import SparkSession
from pyspark.sql.functions import *
from pyspark.sql.types import *

class EnergyFeatureEngineer:
    """Feature engineering for both Spark and Pandas"""

    def __init__(self, spark=None):
        self.spark = spark

    def create_time_features(self, df):
        """Create time-based features"""
        if self.spark and isinstance(df, (DataFrame,)):
            # Spark DataFrame
            df = df.withColumn("hour_sin", sin(2 * 3.14159 * col("hour") / 24))
            df = df.withColumn("hour_cos", cos(2 * 3.14159 * col("hour") / 24))
            df = df.withColumn("day_sin", sin(2 * 3.14159 * col("day_of_week") / 7))
            df = df.withColumn("day_cos", cos(2 * 3.14159 * col("day_of_week") / 7))
        else:
            # Pandas DataFrame
            df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
            df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
            df["day_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
            df["day_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
        return df

    def create_weather_features(self, df):
        """Normalize weather features"""
        weather_cols = ["temperature", "humidity", "wind_speed", "cloud_cover", "air_pressure"]
        
        if self.spark and isinstance(df, (DataFrame,)):
            # Spark normalization
            for col_name in weather_cols:
                if col_name in df.columns:
                    min_val = df.agg(min(col(col_name))).collect()[0][0]
                    max_val = df.agg(max(col(col_name))).collect()[0][0]
                    df = df.withColumn(
                        f"{col_name}_scaled", 
                        (col(col_name) - min_val) / (max_val - min_val + 1e-6)
                    )
        else:
            # Pandas normalization
            for col_name in weather_cols:
                if col_name in df.columns:
                    df[f"{col_name}_scaled"] = (df[col_name] - df[col_name].min()) / (df[col_name].max() - df[col_name].min() + 1e-6)
        return df

    def create_fourier_features(self, df):
        """Create Fourier features - already handled in time features"""
        return df

    def prepare_lstm_input(self, df, feature_cols, sequence_length=24):
        """Prepare sequences for LSTM (Pandas only)"""
        sequences, targets = [], []
        
        # Ensure we have the required columns
        available_cols = [col for col in feature_cols if col in df.columns]
        data = df[available_cols].values
        
        if 'energy_consumption' in df.columns:
            energy = df["energy_consumption"].values
        else:
            energy = df["energy_consumption_kwh"].values  # Fallback
            
        for i in range(len(df) - sequence_length):
            sequences.append(data[i:i + sequence_length])
            targets.append(energy[i + sequence_length])
            
        return np.array(sequences), np.array(targets)