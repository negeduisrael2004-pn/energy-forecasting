# training/train_local_models.py
import os
import pandas as pd
import numpy as np
from models.lstm_model import EnergyLSTMModel
from models.arima_model import EnergyARIMAModel, ARIMAEnsemble
from models.ensemble import EnergyEnsembleModel
import joblib

DATA_DIR = "./data"
MODEL_DIR = "./models"

class LocalModelTrainer:
    """Train models locally using CSV data"""

    def __init__(self):
        os.makedirs(MODEL_DIR, exist_ok=True)
        self.sequence_length = 24
        self.n_features = 5  # energy, temp, humidity, hour_sin, hour_cos

    def train_complete_pipeline(self):
        """Load data and train LSTM, ARIMA, and ensemble models locally"""
        data_file = os.path.join(DATA_DIR, "energy_data.csv")
        if not os.path.exists(data_file):
            print("❌ No local data found. Run the data generator first.")
            return

        df = pd.read_csv(data_file, parse_dates=["timestamp"])
        print(f"📊 Loaded {len(df)} records for training.")

        # Prepare sequences for LSTM
        X_lstm, y_lstm = self.prepare_lstm_sequences(df)
        lstm_model = EnergyLSTMModel(sequence_length=self.sequence_length, n_features=self.n_features)
        lstm_model.build_model()
        lstm_model.train(X_lstm, y_lstm, epochs=10, batch_size=32)
        lstm_model.save_model(os.path.join(MODEL_DIR, "lstm_energy"))
        print("✅ LSTM model trained and saved.")

        # Fit ARIMA ensemble
        arima_ensemble = ARIMAEnsemble()
        arima_ensemble.fit_ensemble(df)
        joblib.dump(arima_ensemble, os.path.join(MODEL_DIR, "arima_ensemble.pkl"))
        print("✅ ARIMA ensemble trained and saved.")

        # Fit meta-ensemble model (simplified)
        ensemble_model = EnergyEnsembleModel()
        # For simplicity, add trained LSTM and ARIMA
        for meter_id in df["meter_id"].unique():
            ensemble_model.add_lstm_model(meter_id, lstm_model)
            ensemble_model.add_arima_model(meter_id, arima_ensemble.models.get(meter_id))
        ensemble_model.save_ensemble(os.path.join(MODEL_DIR, "ensemble_model"))
        print("✅ Ensemble model trained and saved.")

    def prepare_lstm_sequences(self, df):
        """Prepare multivariate sequences for LSTM"""
        sequences = []
        targets = []

        for meter_id in df["meter_id"].unique():
            meter_df = df[df["meter_id"] == meter_id].sort_values("timestamp")
            consumption = meter_df["energy_consumption_kwh"].values
            temperature = meter_df["temperature"].values
            humidity = meter_df["humidity"].values
            hour = meter_df["hour"].values
            hour_sin = np.sin(2 * np.pi * hour / 24)
            hour_cos = np.cos(2 * np.pi * hour / 24)

            for i in range(len(consumption) - self.sequence_length):
                seq = np.column_stack([
                    consumption[i:i+self.sequence_length],
                    temperature[i:i+self.sequence_length],
                    humidity[i:i+self.sequence_length],
                    hour_sin[i:i+self.sequence_length],
                    hour_cos[i:i+self.sequence_length],
                ])
                sequences.append(seq)
                targets.append(consumption[i+self.sequence_length])

        return np.array(sequences), np.array(targets)
