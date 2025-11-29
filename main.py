import threading
import time
import subprocess
import os


def start_spark_streaming():
    """Start Spark Streaming with model inference"""
    print("⚡ Starting Spark Streaming with Real-time Forecasting...")
    from streaming.spark_streaming import EnergyStreamingProcessor
    forecaster = EnergyStreamingProcessor()
    forecaster.start_streaming_processing()

def monitor_predictions():
    """Monitor and display prediction results"""
    print("📈 Prediction Monitor Started...")
    prediction_file = "data/real_time_predictions.csv"
    
    while True:
        if os.path.exists(prediction_file):
            try:
                import pandas as pd
                df = pd.read_csv(prediction_file)
                if len(df) > 0:
                    latest = df.iloc[-1]
                    accuracy = 1 - abs(latest['actual_consumption'] - latest['predicted_consumption']) / latest['actual_consumption']
                    print(f"🎯 Latest Prediction - Actual: {latest['actual_consumption']:.2f}, "
                          f"Predicted: {latest['predicted_consumption']:.2f}, "
                          f"Accuracy: {accuracy:.1%}")
            except:
                pass
        time.sleep(30)

if __name__ == "__main__":
    print("🎯 SMART GRID ENERGY FORECASTING SYSTEM")
    print("=" * 50)
    
    # Step 1: Ensure models are trained
    print("1. Checking trained models...")
    from training.model_trainer import EnergyModelTrainer
    trainer = EnergyModelTrainer()
    trainer.train_complete_pipeline()
    
    # Step 2: Start components
    print("\n2. Starting real-time system...")
    
    
    # Start Spark streaming
    spark_thread = threading.Thread(target=start_spark_streaming, daemon=True)
    spark_thread.start()
    
    # Start monitoring
    monitor_predictions()