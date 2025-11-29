import numpy as np
import joblib

class EnergyEnsembleModel:
    """Local ensemble of LSTM + ARIMA"""
    def __init__(self):
        self.lstm_models = {}
        self.arima_models = {}
        self.model_weights = {}

    def add_lstm_model(self, meter_id, model, weight=0.5):
        self.lstm_models[meter_id] = {'model': model, 'weight': weight}

    def add_arima_model(self, meter_id, model, weight=0.5):
        self.arima_models[meter_id] = {'model': model, 'weight': weight}

    def predict_ensemble(self, meter_id, lstm_input=None, arima_steps=1):
        preds, weights = [], []

        if meter_id in self.lstm_models and lstm_input is not None:
            lstm_pred = self.lstm_models[meter_id]['model'].predict(lstm_input)
            preds.append(lstm_pred[0, 0])
            weights.append(self.lstm_models[meter_id]['weight'])

        if meter_id in self.arima_models:
            arima_pred = self.arima_models[meter_id].predict(steps=arima_steps)
            preds.append(arima_pred[0])
            weights.append(self.arima_models[meter_id]['weight'])

        if preds:
            total = sum(weights)
            normalized = [w / total for w in weights]
            return sum(p * w for p, w in zip(preds, normalized))
        else:
            return None

    def save_ensemble(self, filepath):
        joblib.dump({
            'lstm_models': self.lstm_models,
            'arima_models': self.arima_models,
            'model_weights': self.model_weights
        }, filepath)

    def load_ensemble(self, filepath):
        data = joblib.load(filepath)
        self.lstm_models = data['lstm_models']
        self.arima_models = data['arima_models']
        self.model_weights = data['model_weights']
