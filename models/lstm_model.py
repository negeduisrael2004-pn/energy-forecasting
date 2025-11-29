import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import numpy as np
import joblib
import os
from typing import Tuple

class EnergyLSTMModel:
    """LSTM model for energy consumption forecasting (local)"""

    def __init__(self, sequence_length: int = 24, n_features: int = 5):
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.model = None
        self.scaler = None

    def build_model(self, lstm_units: list = [100, 50], dropout_rate: float = 0.2):
        model = Sequential()
        model.add(LSTM(lstm_units[0], return_sequences=True,
                       input_shape=(self.sequence_length, self.n_features)))
        model.add(BatchNormalization())
        model.add(Dropout(dropout_rate))

        for units in lstm_units[1:]:
            model.add(LSTM(units=units, return_sequences=True))
            model.add(BatchNormalization())
            model.add(Dropout(dropout_rate))

        model.add(LSTM(lstm_units[-1] // 2, return_sequences=False))
        model.add(Dropout(dropout_rate))

        model.add(Dense(64, activation='relu'))
        model.add(BatchNormalization())
        model.add(Dropout(dropout_rate))

        model.add(Dense(32, activation='relu'))
        model.add(Dropout(dropout_rate))

        model.add(Dense(1, activation='linear'))  # regression output
        model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae', 'mape'])
        self.model = model
        return model

    def prepare_sequences(self, data: np.ndarray, targets: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        X, y = [], []
        for i in range(len(data) - self.sequence_length):
            X.append(data[i:(i + self.sequence_length)])
            y.append(targets[i + self.sequence_length])
        return np.array(X), np.array(y)

    def train(self, X_train, y_train, X_val=None, y_val=None, epochs=50, batch_size=32):
        callbacks = []
        if X_val is not None and y_val is not None:
            callbacks = [
                EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True),
                ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=10, min_lr=1e-6)
            ]
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val) if X_val is not None else None,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1,
            shuffle=False
        )
        return history.history

    def predict(self, X):
        return self.model.predict(X, verbose=0)

    def predict_future(self, last_sequence, steps=6):
        predictions = []
        current_sequence = last_sequence.copy()
        for _ in range(steps):
            next_pred = self.predict(current_sequence.reshape(1, self.sequence_length, self.n_features))
            predictions.append(next_pred[0, 0])
            current_sequence = np.roll(current_sequence, -1, axis=0)
            current_sequence[-1, 0] = next_pred[0, 0]
        return np.array(predictions)

    def save_model(self, filepath: str):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        self.model.save(f"{filepath}_model.h5")
        if self.scaler:
            joblib.dump(self.scaler, f"{filepath}_scaler.pkl")

    def load_model(self, filepath: str):
        self.model = tf.keras.models.load_model(f"{filepath}_model.h5")
        try:
            self.scaler = joblib.load(f"{filepath}_scaler.pkl")
        except:
            self.scaler = None
