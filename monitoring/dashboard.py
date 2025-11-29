import pandas as pd
import time
import os
from datetime import datetime

class PredictionDashboard:
    def __init__(self):
        # Try different possible locations
        self.possible_paths = [
            "data/forecasts.csv",
            "./data/forecasts.csv", 
            "../data/forecasts.csv",
            "forecasts.csv"
        ]
        
    def find_forecast_file(self):
        """Find the forecasts.csv file"""
        for path in self.possible_paths:
            if os.path.exists(path):
                print(f"✅ Found: {path}")
                return path
        return None
        
    def display_dashboard(self):
        """Show energy forecasting dashboard"""
        while True:
            os.system('cls' if os.name == 'nt' else 'clear')
            print("🖥️  SMART GRID ENERGY FORECASTING DASHBOARD")
            print("=" * 70)
            print(f"📊 Last Updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            
            data_file = self.find_forecast_file()
            
            if data_file:
                try:
                    df = pd.read_csv(data_file)
                    print(f"📁 File: {data_file}")
                    print(f"📈 Records: {len(df)}")
                    print(f"📋 Columns: {list(df.columns)}")
                    print("\n" + "="*70)
                    
                    # Show the data
                    print(df.to_string(index=False))
                    
                    # Show summary
                    if 'predicted_consumption' in df.columns:
                        total = df['predicted_consumption'].sum()
                        print(f"\n⚡ Total Predicted: {total:.2f} kWh")
                    elif 'avg_consumption' in df.columns:
                        total = df['avg_consumption'].sum() 
                        print(f"\n⚡ Total Average: {total:.2f} kWh")
                        
                except Exception as e:
                    print(f"❌ Error reading file: {e}")
            else:
                print("❌ forecasts.csv not found in any location")
                print("Current directory:", os.getcwd())
                print("Files in data/:", os.listdir('data') if os.path.exists('data') else 'data folder not found')
            
            print("\n🔄 Auto-refreshing every 5 seconds...")
            time.sleep(5)

if __name__ == "__main__":
    dashboard = PredictionDashboard()
    dashboard.display_dashboard()