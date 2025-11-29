import os
import sys

# Add the project root to Python path
os.environ['PYSPARK_SUBMIT_ARGS'] = 'pyspark-shell'
os.environ['HADOOP_HOME'] = 'C:\\hadoop'
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

try:
    from pyspark.sql import SparkSession
    from pyspark.sql.functions import *
    from pyspark.sql.types import *
    from training.feature_engineer import EnergyFeatureEngineer
    import pandas as pd
    import numpy as np
    print("✅ All imports successful")
except ImportError as e:
    print(f"❌ Import error: {e}")
    print("📁 Current directory:", os.getcwd())
    print("📁 Project root:", project_root)
    sys.exit(1)


class EnergyStreamingProcessor:
    """Real-time energy data processing and forecasting (LOCAL MODE)"""

    def __init__(self):
        print("⚡ Initializing Spark Session...")
        self.spark = SparkSession.builder \
            .appName("EnergyForecastingLocal") \
            .master("local[*]") \
            .config("spark.sql.adaptive.enabled", "true") \
            .config("spark.sql.adaptive.coalescePartitions.enabled", "true") \
            .getOrCreate()

        self.spark.sparkContext.setLogLevel("WARN")
        
        print("⚡ Loading Feature Engineer...")
        self.feature_engineer = EnergyFeatureEngineer(self.spark)
        self.setup_streaming_schema()

    def setup_streaming_schema(self):
        """Define schema matching the data generator"""
        self.raw_schema = StructType([
            StructField("timestamp", StringType(), True),
            StructField("meter_id", StringType(), True),
            StructField("energy_consumption", DoubleType(), True),
            StructField("voltage", DoubleType(), True),
            StructField("current", DoubleType(), True),
            StructField("power_factor", DoubleType(), True),
            StructField("temperature", DoubleType(), True),
            StructField("humidity", DoubleType(), True),
            StructField("wind_speed", DoubleType(), True),
            StructField("cloud_cover", DoubleType(), True),
            StructField("air_pressure", DoubleType(), True),
            StructField("hour", IntegerType(), True),
            StructField("day_of_week", IntegerType(), True),
            StructField("month", IntegerType(), True),
            StructField("is_weekend", IntegerType(), True),
            StructField("is_holiday", IntegerType(), True),
            StructField("season", IntegerType(), True)
        ])

    def start_streaming_processing(self, input_file="data/sample_energy.csv"):
        print("\n🚀 Starting LOCAL STREAMING PROCESSOR...")
        print("STEP 1: Checking input file:", input_file)
        
        if not os.path.exists(input_file):
            print(f"❌ ERROR: {input_file} not found. Please generate data first.")
            print("💡 Run: python data/generators/smart_meter_generator.py")
            return

        print("STEP 2: Reading CSV with Spark...")
        try:
            df = self.spark.read.csv(input_file, header=True, schema=self.raw_schema)
            row_count = df.count()
            print(f"✅ Loaded {row_count} rows")
            
            if row_count == 0:
                print("❌ ERROR: CSV loaded but contains NO DATA")
                return
                
        except Exception as e:
            print(f"❌ ERROR reading CSV: {e}")
            return

        print("STEP 3: Applying Feature Engineering...")
        try:
            df_fe = self.feature_engineer.create_time_features(df)
            df_fe = self.feature_engineer.create_weather_features(df_fe)
            print(f"✅ Feature engineering completed. Rows: {df_fe.count()}")
        except Exception as e:
            print(f"❌ Feature engineering failed: {e}")
            return

        print("STEP 4: Aggregating by meter_id...")
        try:
            windowed_df = df_fe.groupBy("meter_id").agg(
                avg("energy_consumption").alias("avg_consumption"),
                avg("temperature").alias("avg_temperature"),
                avg("humidity").alias("avg_humidity"),
                count("*").alias("record_count")
            )
            agg_count = windowed_df.count()
            print(f"✅ Aggregation completed. Meters: {agg_count}")
        except Exception as e:
            print(f"❌ Aggregation failed: {e}")
            return

        print("STEP 5: Converting to Pandas for forecasting...")
        try:
            pandas_df = windowed_df.toPandas()
            print(f"✅ Converted to Pandas. Rows: {len(pandas_df)}")
        except Exception as e:
            print(f"❌ Pandas conversion failed: {e}")
            return

        print("STEP 6: Generating forecasts...")
        forecasts = self.generate_forecasts(pandas_df)
        print(f"✅ Generated {len(forecasts)} forecasts")

        print("STEP 7: Saving forecasts...")
        try:
            output_file = "data/forecasts.csv"
            os.makedirs("data", exist_ok=True)
            pd.DataFrame(forecasts).to_csv(output_file, index=False)
            print(f"✅ Forecasts saved to: {output_file}")
        except Exception as e:
            print(f"❌ Saving forecasts failed: {e}")

        print("\n🎉 Streaming processing completed successfully!")

    def generate_forecasts(self, df):
        """Generate simple forecasts"""
        forecasts = []
        for _, row in df.iterrows():
            # Simple forecast: average consumption with small random variation
            base_forecast = row["avg_consumption"]
            forecast_value = base_forecast * np.random.uniform(0.95, 1.05)
            
            forecasts.append({
                "meter_id": row["meter_id"],
                "avg_consumption": row["avg_consumption"],
                "predicted_consumption": forecast_value,
                "prediction_timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
            })
        return forecasts


if __name__ == "__main__":
    processor = EnergyStreamingProcessor()
    processor.start_streaming_processing()