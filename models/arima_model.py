import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
import pmdarima as pm
import warnings
warnings.filterwarnings('ignore')

class EnergyARIMAModel:
    """ARIMA model (local)"""
    def __init__(self, seasonal_period=24):
        self.model = None
        self.fitted_model = None
        self.order = None
        self.seasonal_order = None
        self.seasonal_period = seasonal_period

    def auto_arima(self, series: pd.Series):
        try:
            model = pm.auto_arima(series, seasonal=True, m=self.seasonal_period,
                                  trace=False, error_action='ignore', stepwise=True)
            self.order = model.order
            self.seasonal_order = model.seasonal_order
        except:
            self.order = (1, 1, 1)
            self.seasonal_order = (1, 1, 1, self.seasonal_period)

    def fit(self, series: pd.Series, exogenous: pd.DataFrame = None):
        self.auto_arima(series)
        if exogenous is not None:
            self.model = SARIMAX(series, exog=exogenous, order=self.order,
                                 seasonal_order=self.seasonal_order,
                                 enforce_stationarity=False, enforce_invertibility=False)
        else:
            self.model = SARIMAX(series, order=self.order, seasonal_order=self.seasonal_order,
                                 enforce_stationarity=False, enforce_invertibility=False)
        self.fitted_model = self.model.fit(disp=False)
        return self.fitted_model

    def predict(self, steps=1, exogenous=None):
        if self.fitted_model is None:
            raise ValueError("Model not fitted")
        return self.fitted_model.forecast(steps=steps, exog=exogenous)

class ARIMAEnsemble:
    """Local ARIMA ensemble"""
    def __init__(self):
        self.models = {}

    def fit_ensemble(self, data: pd.DataFrame, meter_col='meter_id', value_col='energy_consumption'):
        for meter_id in data[meter_col].unique():
            meter_data = data[data[meter_col] == meter_id].sort_index()
            if len(meter_data) < 50:
                continue
            series = meter_data[value_col]
            arima_model = EnergyARIMAModel()
            arima_model.fit(series)
            self.models[meter_id] = arima_model

    def predict_ensemble(self, meter_ids: list, steps=1):
        predictions = {}
        for meter_id in meter_ids:
            if meter_id in self.models:
                predictions[meter_id] = self.models[meter_id].predict(steps)
            else:
                predictions[meter_id] = None
        return predictions
