import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

class SmartMeterDataGenerator:
    """Generate sample energy data with correct column names"""

    def __init__(self, output_file="data/sample_energy.csv", num_rows=500):
        self.output_file = output_file
        self.num_rows = num_rows
        os.makedirs(os.path.dirname(output_file), exist_ok=True)

    def generate_data(self):
        """Generate synthetic data"""
        start_time = datetime.now() - timedelta(hours=self.num_rows)
        timestamps = [start_time + timedelta(hours=i) for i in range(self.num_rows)]
        meter_ids = [f"meter_{i%5}" for i in range(self.num_rows)]  # 5 meters
        energy_consumption = np.random.uniform(0.5, 5.0, size=self.num_rows)
        voltage = np.random.uniform(220, 240, size=self.num_rows)
        current = np.random.uniform(0.5, 10, size=self.num_rows)
        power_factor = np.random.uniform(0.8, 1.0, size=self.num_rows)
        temperature = np.random.uniform(15, 35, size=self.num_rows)
        humidity = np.random.uniform(20, 80, size=self.num_rows)
        wind_speed = np.random.uniform(0, 15, size=self.num_rows)
        cloud_cover = np.random.uniform(0, 1, size=self.num_rows)
        air_pressure = np.random.uniform(990, 1025, size=self.num_rows)
        hour = [ts.hour for ts in timestamps]
        day_of_week = [ts.weekday() for ts in timestamps]
        month = [ts.month for ts in timestamps]
        is_weekend = [1 if ts.weekday() >= 5 else 0 for ts in timestamps]
        is_holiday = [0 for _ in timestamps]  # can customize
        season = [(ts.month%12 + 3)//3 for ts in timestamps]  # 1=Winter, 2=Spring, etc.

        df = pd.DataFrame({
            "timestamp": timestamps,
            "meter_id": meter_ids,
            "energy_consumption": energy_consumption,
            "voltage": voltage,
            "current": current,
            "power_factor": power_factor,
            "temperature": temperature,
            "humidity": humidity,
            "wind_speed": wind_speed,
            "cloud_cover": cloud_cover,
            "air_pressure": air_pressure,
            "hour": hour,
            "day_of_week": day_of_week,
            "month": month,
            "is_weekend": is_weekend,
            "is_holiday": is_holiday,
            "season": season
        })

        df.to_csv(self.output_file, index=False)
        print(f"✅ Sample CSV generated: {self.output_file} with {self.num_rows} rows")

    def start_production(self):
        self.generate_data()


if __name__ == "__main__":
    generator = SmartMeterDataGenerator()
    generator.start_production()
