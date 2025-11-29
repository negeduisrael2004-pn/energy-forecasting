import dash
from dash import html, dcc
from dash.dependencies import Input, Output
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime
import os

class WebDashboard:
    def __init__(self):
        self.app = dash.Dash(__name__)
        self.prediction_file = "data/forecasts.csv"
        self.setup_layout()
        
    def setup_layout(self):
        self.app.layout = html.Div([
            html.H1("🏠 Smart Grid Energy Forecasting Dashboard", 
                   style={'textAlign': 'center', 'color': '#2E86AB'}),
            
            html.Div([
                html.Div([
                    html.H3("Energy Consumption Forecasts"),
                    dcc.Graph(id='live-graph'),
                    dcc.Interval(id='graph-update', interval=5000)
                ], className='six columns'),
                
                html.Div([
                    html.H3("System Overview"),
                    html.Div(id='stats'),
                    html.H3("Recent Forecasts"),
                    html.Table(id='prediction-table')
                ], className='six columns')
            ], className='row'),
            
            html.Div([
                html.H3("Meter Distribution"),
                dcc.Graph(id='meter-chart')
            ])
        ])
        
        self.setup_callbacks()
    
    def setup_callbacks(self):
        @self.app.callback(
            [Output('live-graph', 'figure'),
             Output('stats', 'children'),
             Output('prediction-table', 'children'),
             Output('meter-chart', 'figure')],
            [Input('graph-update', 'n_intervals')]
        )
        def update_dashboard(n):
            if not os.path.exists(self.prediction_file):
                return empty_figure(), "No data yet", "", empty_figure()
                
            df = pd.read_csv(self.prediction_file)
            
            if len(df) == 0:
                return empty_figure(), "No data yet", "", empty_figure()
            
            # Main chart - show predicted consumption
            fig_live = go.Figure()
            
            if 'predicted_consumption' in df.columns:
                fig_live.add_trace(go.Bar(x=df['meter_id'], y=df['predicted_consumption'],
                                         name='Predicted Consumption'))
            elif 'avg_consumption' in df.columns:
                fig_live.add_trace(go.Bar(x=df['meter_id'], y=df['avg_consumption'],
                                         name='Average Consumption'))
            
            fig_live.update_layout(title='Energy Consumption by Meter')
            
            # Stats section
            total_consumption = df['predicted_consumption'].sum() if 'predicted_consumption' in df.columns else df['avg_consumption'].sum()
            stats = html.Div([
                html.P(f"📊 Total Meters: {len(df)}"),
                html.P(f"⚡ Total Consumption: {total_consumption:.2f} kWh"),
                html.P(f"📈 Average per Meter: {total_consumption/len(df):.2f} kWh"),
                html.P(f"⏰ Last Update: {datetime.now().strftime('%H:%M:%S')}")
            ])
            
            # Table with available data
            table_rows = []
            for _, row in df.iterrows():
                consumption = row.get('predicted_consumption', row.get('avg_consumption', 0))
                table_rows.append(html.Tr([
                    html.Td(row['meter_id']),
                    html.Td(f"{consumption:.2f} kWh"),
                    html.Td("Forecast" if 'predicted_consumption' in df.columns else "Average")
                ]))
            
            table = html.Table([
                html.Thead(html.Tr([html.Th('Meter ID'), html.Th('Consumption'), html.Th('Type')])),
                html.Tbody(table_rows)
            ])
            
            # Meter distribution chart
            fig_meter = go.Figure()
            if 'predicted_consumption' in df.columns:
                fig_meter.add_trace(go.Pie(labels=df['meter_id'], values=df['predicted_consumption'],
                                          name='Consumption Distribution'))
            elif 'avg_consumption' in df.columns:
                fig_meter.add_trace(go.Pie(labels=df['meter_id'], values=df['avg_consumption'],
                                          name='Consumption Distribution'))
            fig_meter.update_layout(title='Consumption Distribution by Meter')
            
            return fig_live, stats, table, fig_meter
    
    def run(self):
        self.app.run(debug=True, host='127.0.0.1', port=8050)

def empty_figure():
    return go.Figure().update_layout(title='Waiting for data...')

if __name__ == "__main__":
    dashboard = WebDashboard()
    print("🌐 Starting Web Dashboard at: http://127.0.0.1:8050")
    dashboard.run()