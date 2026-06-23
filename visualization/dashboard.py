import dash
from dash import dcc, html
from dash.dependencies import Input, Output
import plotly.graph_objs as go
import threading
import logging

logger = logging.getLogger(__name__)

# Global thread-safe state to hold latest data for visualization
dashboard_state = {
    'time': [],
    'temp_actual': [],
    'temp_pred': [],
    'vib_actual': [],
    'vib_pred': [],
    'pres_actual': [],
    'pres_pred': [],
    'loss': [],
    'lock': threading.Lock()
}

def update_dashboard_state(t, t_act, t_pred, v_act, v_pred, p_act, p_pred, loss_val):
    """Updates the global state securely. Keeps the last 100 points."""
    with dashboard_state['lock']:
        dashboard_state['time'].append(t)
        dashboard_state['temp_actual'].append(t_act)
        dashboard_state['temp_pred'].append(t_pred)
        dashboard_state['vib_actual'].append(v_act)
        dashboard_state['vib_pred'].append(v_pred)
        dashboard_state['pres_actual'].append(p_act)
        dashboard_state['pres_pred'].append(p_pred)
        dashboard_state['loss'].append(loss_val)
        
        # Keep buffer bounded to prevent memory issues
        max_points = 200
        if len(dashboard_state['time']) > max_points:
            for key in dashboard_state.keys():
                if key != 'lock':
                    dashboard_state[key] = dashboard_state[key][-max_points:]

# Initialize Dash App
app = dash.Dash(__name__, title="Digital Twin Dashboard")

# Layout
app.layout = html.Div(style={'backgroundColor': '#111111', 'color': '#ffffff', 'fontFamily': 'Arial'}, children=[
    html.H1("Aviation Engine Digital Twin (PINN)", style={'textAlign': 'center', 'padding': '20px'}),
    
    html.Div([
        html.Div([dcc.Graph(id='temp-graph')], style={'width': '48%', 'display': 'inline-block'}),
        html.Div([dcc.Graph(id='vib-graph')], style={'width': '48%', 'display': 'inline-block'})
    ]),
    
    html.Div([
        html.Div([dcc.Graph(id='loss-graph')], style={'width': '48%', 'display': 'inline-block', 'marginTop': '20px'}),
    ]),
    
    dcc.Interval(
        id='interval-component',
        interval=1000, # in milliseconds
        n_intervals=0
    )
])

@app.callback(
    [Output('temp-graph', 'figure'),
     Output('vib-graph', 'figure'),
     Output('loss-graph', 'figure')],
    [Input('interval-component', 'n_intervals')]
)
def update_graphs(n):
    with dashboard_state['lock']:
        times = list(dashboard_state['time'])
        t_act = list(dashboard_state['temp_actual'])
        t_pred = list(dashboard_state['temp_pred'])
        v_act = list(dashboard_state['vib_actual'])
        v_pred = list(dashboard_state['vib_pred'])
        loss = list(dashboard_state['loss'])

    # Temperature Plot
    temp_fig = go.Figure()
    temp_fig.add_trace(go.Scatter(x=times, y=t_act, mode='lines', name='Actual Temp (C)', line=dict(color='cyan')))
    temp_fig.add_trace(go.Scatter(x=times, y=t_pred, mode='lines+markers', name='PINN Temp (C)', line=dict(color='red', dash='dash')))
    temp_fig.update_layout(title='Temperature: Actual vs PINN', plot_bgcolor='#222', paper_bgcolor='#111', font=dict(color='#fff'))

    # Vibration Plot
    vib_fig = go.Figure()
    vib_fig.add_trace(go.Scatter(x=times, y=v_act, mode='lines', name='Actual Vib (g)', line=dict(color='lime')))
    vib_fig.add_trace(go.Scatter(x=times, y=v_pred, mode='lines+markers', name='PINN Vib (g)', line=dict(color='orange', dash='dash')))
    vib_fig.update_layout(title='Vibration: Actual vs PINN', plot_bgcolor='#222', paper_bgcolor='#111', font=dict(color='#fff'))

    # Loss Plot
    loss_fig = go.Figure()
    loss_fig.add_trace(go.Scatter(x=times, y=loss, mode='lines', name='Training Loss', line=dict(color='magenta')))
    loss_fig.update_layout(title='PINN Real-time Loss (Data + Physics)', plot_bgcolor='#222', paper_bgcolor='#111', font=dict(color='#fff'))

    return temp_fig, vib_fig, loss_fig

def run_dashboard(host='127.0.0.1', port=8050):
    """Runs the Dash server."""
    logger.info(f"Starting dashboard on http://{host}:{port}")
    # Run server without reloader to prevent issues when threaded
    app.run_server(debug=False, host=host, port=port, use_reloader=False)

if __name__ == '__main__':
    run_dashboard()
