import dash
from dash import dcc, html, Input, Output
import plotly.graph_objects as go
import pandas as pd
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from database.results_db import ResultsDB

db = ResultsDB()

app = dash.Dash(__name__, title="LLM Eval Dashboard")

BG_COLOR = "#0f0f1a"
CARD_COLOR = "#1a1a2e"
TEXT_COLOR = "#ffffff"

app.layout = html.Div(
    style={"backgroundColor": BG_COLOR, "color": TEXT_COLOR, "fontFamily": "monospace", "minHeight": "100vh", "padding": "20px"},
    children=[
        html.Div(
            style={"textAlign": "center", "marginBottom": "30px"},
            children=[
                html.H1("LLM Observability & Evaluation Framework", style={"margin": "0", "paddingTop": "20px"}),
                html.H4("Real-time model comparison and evaluation metrics", style={"color": "#aaaaaa", "marginTop": "5px"})
            ]
        ),
        
        html.Div(
            style={"display": "flex", "alignItems": "center", "justifyContent": "center", "gap": "20px", "marginBottom": "30px"},
            children=[
                dcc.Dropdown(
                    id="run-selector",
                    style={"width": "400px", "color": "#000000", "fontFamily": "monospace"},
                    clearable=False
                ),
                html.Button("Refresh Data", id="refresh-btn", style={"padding": "10px 20px", "fontFamily": "monospace", "cursor": "pointer"}),
                dcc.Interval(id="auto-refresh", interval=60*1000, n_intervals=0)
            ]
        ),
        
        html.Div(
            style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "20px", "marginBottom": "20px"},
            children=[
                html.Div(
                    style={"backgroundColor": CARD_COLOR, "padding": "15px", "borderRadius": "8px"},
                    children=[dcc.Graph(id="radar-chart")]
                ),
                html.Div(
                    style={"backgroundColor": CARD_COLOR, "padding": "15px", "borderRadius": "8px"},
                    children=[dcc.Graph(id="trends-chart")]
                )
            ]
        ),
        
        html.Div(
            style={"backgroundColor": CARD_COLOR, "padding": "15px", "borderRadius": "8px", "marginBottom": "20px"},
            children=[dcc.Graph(id="question-chart")]
        ),
        
        html.Div(
            style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "20px"},
            children=[
                html.Div(
                    style={"backgroundColor": CARD_COLOR, "padding": "15px", "borderRadius": "8px"},
                    children=[dcc.Graph(id="latency-chart")]
                ),
                html.Div(
                    style={"backgroundColor": CARD_COLOR, "padding": "15px", "borderRadius": "8px"},
                    children=[dcc.Graph(id="scatter-chart")]
                )
            ]
        )
    ]
)

def create_empty_fig(title):
    fig = go.Figure()
    fig.add_annotation(
        text="No data available",
        xref="paper", yref="paper",
        x=0.5, y=0.5, showarrow=False,
        font=dict(size=20, color="#aaaaaa")
    )
    fig.update_layout(
        title=dict(text=title, font=dict(family="monospace")),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="monospace")
    )
    return fig

def apply_common_layout(fig, title):
    fig.update_layout(
        title=dict(text=title, font=dict(family="monospace")),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="monospace"),
        margin=dict(l=40, r=40, t=60, b=40)
    )
    return fig

@app.callback(
    [Output("run-selector", "options"),
     Output("run-selector", "value"),
     Output("radar-chart", "figure"),
     Output("trends-chart", "figure"),
     Output("question-chart", "figure"),
     Output("latency-chart", "figure"),
     Output("scatter-chart", "figure")],
    [Input("refresh-btn", "n_clicks"),
     Input("auto-refresh", "n_intervals"),
     Input("run-selector", "value")]
)
def update_dashboard(n_clicks, n_intervals, selected_run_id):
    ctx = dash.callback_context
    trigger = ctx.triggered[0]["prop_id"].split(".")[0] if ctx.triggered else None

    run_ids = db.get_run_ids()
    options = [{"label": f"Run: {r[:8]}...", "value": r} for r in run_ids]
    
    if not selected_run_id or selected_run_id not in run_ids:
        selected_run_id = run_ids[0] if run_ids else None
        
    if not selected_run_id:
        empty_radar = create_empty_fig("Model Comparison (Radar)")
        empty_trends = create_empty_fig("Metric Trends Across Runs")
        empty_q = create_empty_fig("Per-Question Breakdown")
        empty_lat = create_empty_fig("Latency Distribution")
        empty_scat = create_empty_fig("Token vs Quality Scatter")
        return options, None, empty_radar, empty_trends, empty_q, empty_lat, empty_scat

    df_run = db.get_results_by_run(selected_run_id)
    if df_run.empty:
        radar_fig = create_empty_fig("Model Comparison (Radar)")
        q_fig = create_empty_fig("Per-Question Breakdown")
        lat_fig = create_empty_fig("Latency Distribution")
        scat_fig = create_empty_fig("Token vs Quality Scatter")
    else:
        # Radar
        radar_metrics = ["rouge1_f1", "rouge2_f1", "rougeL_f1", "bertscore_f1", "answer_relevancy", "faithfulness", "overall_score"]
        available_metrics = [m for m in radar_metrics if m in df_run.columns]
        radar_df = df_run.groupby("model")[available_metrics].mean().fillna(0).reset_index()
        
        radar_fig = go.Figure()
        for _, row in radar_df.iterrows():
            model_name = row["model"]
            values = [row[m] for m in available_metrics]
            if values:
                values.append(values[0])
                theta = available_metrics + [available_metrics[0]]
            else:
                theta = []
                
            radar_fig.add_trace(go.Scatterpolar(
                r=values,
                theta=theta,
                fill="toself",
                name=model_name
            ))
        radar_fig = apply_common_layout(radar_fig, "Model Comparison (Radar)")
        radar_fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 1])))

        # Per-Question
        q_fig = go.Figure()
        for model in df_run["model"].unique():
            model_df = df_run[df_run["model"] == model]
            q_fig.add_trace(go.Bar(
                x=model_df["question_id"],
                y=model_df.get("overall_score", [0]*len(model_df)),
                name=model
            ))
        q_fig = apply_common_layout(q_fig, "Per-Question Breakdown")
        q_fig.update_layout(barmode="group", xaxis_title="Question ID", yaxis_title="Overall Score")

        # Latency Histogram
        lat_fig = go.Figure()
        for model in df_run["model"].unique():
            model_df = df_run[df_run["model"] == model]
            lat_fig.add_trace(go.Histogram(
                x=model_df.get("latency_seconds", []),
                name=model,
                opacity=0.7
            ))
        lat_fig = apply_common_layout(lat_fig, "Latency Distribution")
        lat_fig.update_layout(barmode="overlay", xaxis_title="Latency (seconds)", yaxis_title="Count")

        # Scatter
        scat_fig = go.Figure()
        for model in df_run["model"].unique():
            model_df = df_run[df_run["model"] == model]
            scat_fig.add_trace(go.Scatter(
                x=model_df.get("total_tokens", []),
                y=model_df.get("overall_score", []),
                mode="markers",
                name=model,
                marker=dict(size=10)
            ))
        scat_fig = apply_common_layout(scat_fig, "Token vs Quality Scatter")
        scat_fig.update_layout(xaxis_title="Total Tokens", yaxis_title="Overall Score")

    all_df = db.get_all_results()
    if all_df.empty or "overall_score" not in all_df.columns:
        trends_fig = create_empty_fig("Metric Trends Across Runs")
    else:
        run_groups = all_df.groupby(["run_id", "model"]).agg({"overall_score": "mean", "timestamp": "min"}).reset_index()
        sorted_runs = run_groups.sort_values("timestamp")["run_id"].drop_duplicates().tolist()
        run_to_index = {r: i+1 for i, r in enumerate(sorted_runs)}
        
        run_groups["run_index"] = run_groups["run_id"].map(run_to_index)
        run_groups = run_groups.sort_values("run_index")
        
        trends_fig = go.Figure()
        for model in run_groups["model"].unique():
            model_df = run_groups[run_groups["model"] == model]
            trends_fig.add_trace(go.Scatter(
                x=model_df["run_index"],
                y=model_df["overall_score"],
                mode="lines+markers",
                name=model
            ))
        trends_fig = apply_common_layout(trends_fig, "Metric Trends Across Runs")
        trends_fig.update_layout(xaxis_title="Run Index", yaxis_title="Mean Overall Score")
        trends_fig.update_xaxes(tickformat="d")

    return options, selected_run_id, radar_fig, trends_fig, q_fig, lat_fig, scat_fig

if __name__ == "__main__":
    app.run_server(host="0.0.0.0", port=8050, debug=False)
