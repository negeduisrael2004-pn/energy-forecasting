import os
import sys
import pandas as pd
import numpy as np

# Add the project root to Python path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

try:
    from models.lstm_model import EnergyLSTMModel
    from models.arima_model import ARIMAEnsemble
    from models.ensemble import EnergyEnsembleModel
    from config.settings import Config
    import joblib
    print("✅ All imports successful")
except ImportError as e:
    print(f"❌ Import error: {e}")
    print("📁 Current directory:", os.getcwd())
    print("📁 Project root:", project_root)
    sys.exit(1)

class EnergyModelTrainer:
    """Local model trainer using CSV input"""

    def __init__(self, input_file="data/sample_energy.csv"):
        self.input_file = input_file
        os.makedirs("models", exist_ok=True)

    def train_complete_pipeline(self):
        # Check if input file exists
        if not os.path.exists(self.input_file):
            print(f"❌ File not found: {self.input_file}")
            print("💡 Please run the data generator first:")
            print("   python data/generators/smart_meter_generator.py")
            return
            
        # Load CSV
        df = pd.read_csv(self.input_file)
        print(f"✅ Loaded {len(df)} rows from {self.input_file}")
        print(f"📊 Columns: {list(df.columns)}")

        # Check if we have the required columns
        required_cols = ['meter_id', 'energy_consumption', 'timestamp']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            print(f"❌ Missing columns: {missing_cols}")
            print(f"📊 Available columns: {list(df.columns)}")
            return

        # Example: prepare data for meter_1
        meter_id = "meter_1"
        meter_df = df[df['meter_id'] == meter_id].sort_values('timestamp')
        print(f"📈 Training for {meter_id} with {len(meter_df)} records")

        if len(meter_df) < Config.SEQUENCE_LENGTH + 1:
            print(f"⚠️ Not enough data to train LSTM for {meter_id}")
            print(f"   Need: {Config.SEQUENCE_LENGTH + 1}, Have: {len(meter_df)}")
            return

        # Prepare features for LSTM
        available_features = [col for col in Config.NUMERIC_FEATURES + Config.CATEGORICAL_FEATURES 
                            if col in meter_df.columns]
        print(f"📊 Using features: {available_features}")
        
        X_data = meter_df[available_features].values
        y_data = meter_df['energy_consumption'].values

        # Build and train LSTM
        print("🧠 Building LSTM model...")
        lstm_model = EnergyLSTMModel(
            sequence_length=Config.SEQUENCE_LENGTH, 
            n_features=len(available_features)
        )
        lstm_model.build_model()
        
        # Prepare sequences
        print("📦 Preparing sequences for LSTM...")
        if len(X_data) > Config.SEQUENCE_LENGTH:
            X_seq, y_seq = lstm_model.prepare_sequences(X_data, y_data)
            print(f"✅ Created {len(X_seq)} sequences")
            
            # Split train/test
            split_idx = int(0.8 * len(X_seq))
            X_train, X_test = X_seq[:split_idx], X_seq[split_idx:]
            y_train, y_test = y_seq[:split_idx], y_seq[split_idx:]

            print(f"📚 Training set: {len(X_train)}, Test set: {len(X_test)}")
            
            if len(X_train) > 0:
                print("🏋️ Training LSTM model...")
                lstm_model.train(X_train, y_train, X_test, y_test, epochs=5)  # Reduced for testing
                lstm_model.save_model(f"models/lstm_{meter_id}")
                print(f"✅ LSTM model saved for {meter_id}")
            else:
                print("❌ Not enough sequences for LSTM training")
        else:
            print("❌ Not enough data for sequence preparation")

        # Fit ARIMA (simpler approach)
        print("📈 Training ARIMA model...")
        try:
            arima_ensemble = ARIMAEnsemble()
            # Create a DataFrame with the expected structure
            arima_data = pd.DataFrame({
                'meter_id': [meter_id] * len(meter_df),
                'energy_consumption': meter_df['energy_consumption'].values
            })
            arima_ensemble.fit_ensemble(arima_data, value_col='energy_consumption')
            
            # Save ARIMA models
            arima_output = f"models/arima_{meter_id}.pkl"
            joblib.dump(arima_ensemble, arima_output)
            print(f"✅ ARIMA model saved for {meter_id}")
        except Exception as e:
            print(f"❌ ARIMA training failed: {e}")

        # Build ensemble
        print("🤖 Building ensemble model...")
        try:
            ensemble = EnergyEnsembleModel()
            ensemble.add_lstm_model(meter_id, lstm_model, weight=0.6)
            
            # Add ARIMA models to ensemble
            for mid, model in arima_ensemble.models.items():
                ensemble.add_arima_model(mid, model, weight=0.4)
                
            ensemble.save_ensemble(f"models/ensemble_{meter_id}")
            print(f"✅ Ensemble model saved for {meter_id}")
        except Exception as e:
            print(f"❌ Ensemble creation failed: {e}")

        print("🎉 Training pipeline completed!")

if __name__ == "__main__":
    print("🚀 Starting Model Training...")
    trainer = EnergyModelTrainer()
    trainer.train_complete_pipeline()