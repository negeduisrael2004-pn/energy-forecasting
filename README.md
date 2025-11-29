# Smart Grid Energy Consumption Forecasting

Real-time energy consumption forecasting using Spark Streaming, LSTM networks, and ARIMA models with ensemble methods.

## 🚀 Features

- **Spark Streaming** for real-time data processing
- **LSTM Neural Networks** for deep learning forecasts  
- **ARIMA Models** for statistical time series forecasting
- **Ensemble Methods** combining LSTM + ARIMA predictions
- **Web Dashboard** for real-time visualization
- **Multivariate models** incorporating weather and calendar data

## 📁 Project Structure
energy_forecasting/
├── data/ # Data generators and sample data
├── models/ # LSTM, ARIMA, and Ensemble models
├── training/ # Model training pipelines
├── streaming/ # Spark Streaming processors
├── monitoring/ # Web dashboard and monitoring
├── config/ # Configuration settings
└── main.py # Main orchestrator


## 🛠️ Installation & Usage

1. Install dependencies:
```bash
pip install -r requirements.txt

python main.py

View dashboard: http://127.0.0.1:8050

📊 Results
The system demonstrates real-time energy consumption forecasting using multi-model ensemble approach with Spark-based distributed processing.

🔧 Technologies
Apache Spark & PySpark

TensorFlow/Keras (LSTM)

Statsmodels (ARIMA)

Dash/Plotly (Dashboard)

Pandas, NumPy, Scikit-learn