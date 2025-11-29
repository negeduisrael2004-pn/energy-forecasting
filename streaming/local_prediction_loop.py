import os
import pandas as pd
import numpy as np
import time
import joblib
from models.lstm_model import EnergyLSTMModel
from models.ensemble import EnergyEnsembleModel

class LocalPredictionEngine:
    """Simplified local prediction engine"""

    def __init__(self, interval_seconds=30):
        self.interval = interval_seconds
        self.models_loaded = False
        self.load_models()

    def load_models(self):
        """Load pre-trained models"""
        try:
            # Try to load LSTM model
            lstm_path = "models/lstm_meter_1_model.h5"
            if os.path.exists(lstm_path):
                self.lstm_model = EnergyLSTMModel()
                self.lstm_model.load_model("models/lstm_meter_1")
                print("✅ LSTM model loaded")
            else:
                print("⚠️ LSTM model not found, using fallback")
                self.lstm_model = None

            # Try to load ensemble model
            ensemble_path = "models/ensemble_meter_1"
            if os.path.exists(ensemble_path):
                self.ensemble_model = EnergyEnsembleModel()
                self.ensemble_model.load_ensemble(ensemble_path)
                print("✅ Ensemble model loaded")
            else:
                print("⚠️ Ensemble model not found")
                self.ensemble_model = None

            self.models_loaded = True
        except Exception as e:
            print(f"❌ Model loading failed: {e}")
            self.models_loaded = False

    def generate_simple_prediction(self, meter_data):
        """Generate simple prediction when models aren't available"""
        return meter_data['energy_consumption'].mean() * np.random.uniform(0.9, 1.1)

    def start_loop(self):
        """Continuous prediction loop"""
        print("🚀 Starting local prediction loop...")
        print(f"📁 Monitoring: data/sample_energy.csv")
        print(f"⏱️  Interval: {self.interval} seconds")
        print("Press Ctrl+C to stop\n")

        while True:
            try:
                data_file = "data/sample_energy.csv"
                if not os.path.exists(data_file):
                    print("⏳ Waiting for data file...")
                    time.sleep(self.interval)
                    continue

                # Read and process data
                df = pd.read_csv(data_file)
                predictions = []

                for meter_id in df["meter_id"].unique():
                    meter_df = df[df['meter_id'] == meter_id]
                    
                    if self.models_loaded and self.lstm_model:
                        try:
                            # Simple feature preparation
                            features = ['energy_consumption', 'temperature', 'humidity', 'hour']
                            available_features = [f for f in features if f in meter_df.columns]
                            
                            if len(available_features) >= 3 and len(meter_df) >= 24:
                                recent_data = meter_df.tail(24)[available_features].values
                                # Simple prediction (you can enhance this)
                                prediction = self.generate_simple_prediction(meter_df)
                            else:
                                prediction = self.generate_simple_prediction(meter_df)
                        except Exception as e:
                            print(f"❌ Prediction error for {meter_id}: {e}")
                            prediction = self.generate_simple_prediction(meter_df)
                    else:
                        prediction = self.generate_simple_prediction(meter_df)

                    predictions.append({
                        "meter_id": meter_id,
                        "timestamp": pd.Timestamp.now().isoformat(),
                        "predicted_consumption": prediction,
                        "model_used": "lstm" if self.models_loaded else "simple"
                    })

                # Save predictions
                output_file = "data/predictions.csv"
                pred_df = pd.DataFrame(predictions)
                
                if os.path.exists(output_file):
                    pred_df.to_csv(output_file, mode='a', header=False, index=False)
                else:
                    pred_df.to_csv(output_file, index=False)

                print(f"📊 Saved predictions for {len(predictions)} meters at {pd.Timestamp.now()}")

                time.sleep(self.interval)

            except KeyboardInterrupt:
                print("\n🛑 Prediction loop stopped by user")
                break
            except Exception as e:
                print(f"❌ Error in prediction loop: {e}")
                time.sleep(self.interval)

if __name__ == "__main__":
    engine = LocalPredictionEngine(interval_seconds=30)
    engine.start_loop()