# --- Compatibility patch for Dash + Python 3.12 ---
import pkgutil
if not hasattr(pkgutil, "find_loader"):
    from importlib.util import find_spec as _find_spec
    pkgutil.find_loader = lambda name: _find_spec(name)
# ---------------------------------------------------

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, html, dcc, dash_table, Input, Output
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings("ignore")

data = pd.read_csv("income_dataset.csv")
print("✅ Dataset loaded successfully!")
print("Shape:", data.shape)

# Identify target column
possible_targets = [c for c in data.columns if "income" in c.lower() or "salary" in c.lower()]
if len(possible_targets) == 0:
    raise ValueError("No column related to 'income' or 'salary' found!")
target_col = possible_targets[0]

# Create income range bins
if np.issubdtype(data[target_col].dtype, np.number):
    data["_income_range"] = pd.qcut(data[target_col], 4, labels=["Low", "Medium-Low", "Medium-High", "High"])
else:
    data["_income_range"] = data[target_col].astype(str)


id_cols = [c for c in data.columns if "id" in c.lower() or "name" in c.lower()]
drop_cols = list(set([target_col, "_income_range"] + id_cols))

X = data.drop(columns=drop_cols, errors="ignore")
y = data["_income_range"]


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)


numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
categorical_features = X.select_dtypes(include=["object", "category"]).columns.tolist()

numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="constant", fill_value="MISSING")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])
preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

rf_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(n_estimators=200, random_state=42))
])
gb_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", GradientBoostingClassifier(random_state=42))
])

rf_model.fit(X_train, y_train)
gb_model.fit(X_train, y_train)

rf_acc = accuracy_score(y_test, rf_model.predict(X_test))
gb_acc = accuracy_score(y_test, gb_model.predict(X_test))

best_model = rf_model if rf_acc > gb_acc else gb_model
best_name = "Random Forest" if rf_acc > gb_acc else "Gradient Boosting"

print(f"✅ Using {best_name} model (Accuracy = {max(rf_acc, gb_acc):.4f})")


proba = best_model.predict_proba(X)
classes = best_model.named_steps["classifier"].classes_

# Calculate prediction confidence (max probability across all classes)
data["pred_income_range"] = best_model.predict(X)
data["score"] = proba.max(axis=1)  # Confidence score for predicted class
data["loan_repay_possible"] = np.where(data["score"] >= 0.8, "Yes", "No")


app = Dash(__name__)
app.title = "Income Estimation Dashboard"

# Identify filterable columns
filter_cols = [col for col in categorical_features if data[col].nunique() <= 10]

# =============================
# 8. POWERBI-STYLE LAYOUT
# =============================
app.layout = html.Div([
    # Header Bar
    html.Div([
        html.Div([
            html.H2("💰 Income Estimation & Loan Repayment Analytics", 
                   style={"margin": "0", "color": "white", "fontWeight": "600"})
        ], style={"flex": "1"}),
        html.Div([
            html.Span(f"Model: {best_name} | Accuracy: {max(rf_acc, gb_acc):.1%}", 
                     style={"color": "#FFD700", "fontSize": "14px", "fontWeight": "500"})
        ])
    ], style={
        "background": "linear-gradient(135deg, #667eea 0%, #764ba2 100%)",
        "padding": "20px 30px",
        "display": "flex",
        "alignItems": "center",
        "justifyContent": "space-between",
        "boxShadow": "0 4px 6px rgba(0,0,0,0.1)"
    }),

    # Filter Panel
    html.Div([
        html.Div([
            html.Label("Filter by Feature", style={"fontSize": "12px", "fontWeight": "600", "color": "#666", "marginBottom": "5px"}),
            dcc.Dropdown(
                id="filter-column",
                options=[{"label": c.replace("_", " ").title(), "value": c} for c in filter_cols],
                value=filter_cols[0] if filter_cols else None,
                style={"fontSize": "13px"}
            )
        ], style={"flex": "1", "marginRight": "15px"}),

        html.Div([
            html.Label("Filter Value", style={"fontSize": "12px", "fontWeight": "600", "color": "#666", "marginBottom": "5px"}),
            dcc.Dropdown(id="filter-value", style={"fontSize": "13px"})
        ], style={"flex": "1", "marginRight": "15px"}),

        html.Div([
            html.Label("Repayment Threshold", style={"fontSize": "12px", "fontWeight": "600", "color": "#666", "marginBottom": "5px"}),
            dcc.Slider(
                id="threshold-slider",
                min=0.0, max=1.0, step=0.05, value=0.8,
                marks={0: "0", 0.5: "0.5", 1.0: "1.0"},
                tooltip={"placement": "bottom", "always_visible": True}
            )
        ], style={"flex": "1"})
    ], style={
        "display": "flex",
        "padding": "20px 30px",
        "background": "#f8f9fa",
        "borderBottom": "1px solid #e0e0e0"
    }),

    # Main Content Area
    html.Div([
        # KPI Cards Row
        html.Div(id="kpi-cards", style={
            "display": "flex",
            "gap": "20px",
            "marginBottom": "20px"
        }),

        # Charts Grid
        html.Div([
            # Left Column
            html.Div([
                html.Div([
                    dcc.Graph(id="income-dist", config={"displayModeBar": False}, 
                             style={"height": "280px"})
                ], style={
                    "background": "white",
                    "borderRadius": "8px",
                    "padding": "15px",
                    "boxShadow": "0 2px 4px rgba(0,0,0,0.08)",
                    "marginBottom": "20px"
                }),
                html.Div([
                    dcc.Graph(id="score-dist", config={"displayModeBar": False}, 
                             style={"height": "280px"})
                ], style={
                    "background": "white",
                    "borderRadius": "8px",
                    "padding": "15px",
                    "boxShadow": "0 2px 4px rgba(0,0,0,0.08)"
                })
            ], style={"flex": "1", "marginRight": "20px"}),

            # Right Column
            html.Div([
                html.Div([
                    dcc.Graph(id="repay-pie", config={"displayModeBar": False}, 
                             style={"height": "280px"})
                ], style={
                    "background": "white",
                    "borderRadius": "8px",
                    "padding": "15px",
                    "boxShadow": "0 2px 4px rgba(0,0,0,0.08)",
                    "marginBottom": "20px"
                }),
                html.Div([
                    dcc.Graph(id="model-bar", config={"displayModeBar": False}, 
                             style={"height": "280px"})
                ], style={
                    "background": "white",
                    "borderRadius": "8px",
                    "padding": "15px",
                    "boxShadow": "0 2px 4px rgba(0,0,0,0.08)"
                })
            ], style={"flex": "1"})
        ], style={"display": "flex"})
    ], style={
        "padding": "30px",
        "background": "#f0f2f5",
        "height": "calc(100vh - 180px)",
        "overflow": "hidden"
    })
], style={
    "fontFamily": "'Segoe UI', Tahoma, Geneva, Verdana, sans-serif",
    "margin": "0",
    "padding": "0",
    "height": "100vh",
    "overflow": "hidden"
})



@app.callback(
    Output("filter-value", "options"),
    Input("filter-column", "value")
)
def update_filter_values(selected_col):
    if selected_col:
        options = [{"label": str(v), "value": v} for v in sorted(data[selected_col].dropna().unique())]
        return options
    return []

@app.callback(
    [Output("kpi-cards", "children"),
     Output("income-dist", "figure"),
     Output("repay-pie", "figure"),
     Output("score-dist", "figure"),
     Output("model-bar", "figure")],
    [Input("filter-column", "value"),
     Input("filter-value", "value"),
     Input("threshold-slider", "value")]
)
def update_dashboard(filter_col, filter_val, threshold):
    df = data.copy()
    if filter_col and filter_val:
        df = df[df[filter_col] == filter_val]

    df["loan_repay_possible"] = np.where(df["score"] >= threshold, "Yes", "No")

    repay_rate = df["loan_repay_possible"].value_counts(normalize=True).get("Yes", 0) * 100
    total_records = len(df)
    high_confidence_pct = (df["score"] >= 0.8).sum() / len(df) * 100
    avg_confidence = df["score"].mean() * 100  # Convert to percentage

    # KPI Cards
    kpi_cards = [
        create_kpi_card("Total Records", f"{total_records:,}", "📊", "#667eea"),
        create_kpi_card("Model Confidence", f"{avg_confidence:.1f}%", "🎯", "#764ba2"),
        create_kpi_card("Repayment Likely", f"{repay_rate:.1f}%", "💰", "#f093fb"),
        create_kpi_card("Strong Predictions", f"{high_confidence_pct:.1f}%", "⭐", "#4facfe")
    ]

    # Income Distribution Chart
    income_fig = px.histogram(
        df, x="_income_range", 
        color="_income_range",
        color_discrete_sequence=["#667eea", "#764ba2", "#f093fb", "#4facfe"]
    )
    income_fig.update_layout(
        title={"text": "Income Range Distribution", "font": {"size": 16, "color": "#333"}},
        showlegend=False,
        margin=dict(l=40, r=20, t=40, b=40),
        plot_bgcolor="white",
        paper_bgcolor="white",
        xaxis_title="",
        yaxis_title="Count"
    )

    # Repayment Pie Chart
    repay_fig = px.pie(
        df, names="loan_repay_possible",
        color_discrete_sequence=["#667eea", "#f093fb"],
        hole=0.4
    )
    repay_fig.update_layout(
        title={"text": "Loan Repayment Possibility", "font": {"size": 16, "color": "#333"}},
        margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor="white"
    )

    # Score Distribution
    score_fig = px.histogram(
        df, x="score", nbins=25, 
        color="loan_repay_possible",
        color_discrete_sequence=["#667eea", "#f093fb"]
    )
    score_fig.update_layout(
        title={"text": "Predicted Score Distribution", "font": {"size": 16, "color": "#333"}},
        margin=dict(l=40, r=20, t=40, b=40),
        plot_bgcolor="white",
        paper_bgcolor="white",
        xaxis_title="Score",
        yaxis_title="Count",
        legend=dict(title="Repayment")
    )

    # Model Comparison
    model_perf = pd.DataFrame({
        "Model": ["Random Forest", "Gradient Boosting"],
        "Accuracy": [rf_acc, gb_acc]
    })
    model_fig = px.bar(
        model_perf, x="Model", y="Accuracy", 
        color="Model",
        text=[f"{acc:.1%}" for acc in model_perf["Accuracy"]],
        color_discrete_sequence=["#667eea", "#764ba2"]
    )
    model_fig.update_traces(textposition="outside")
    model_fig.update_layout(
        title={"text": "Model Performance Comparison", "font": {"size": 16, "color": "#333"}},
        showlegend=False,
        margin=dict(l=40, r=20, t=40, b=40),
        plot_bgcolor="white",
        paper_bgcolor="white",
        yaxis_range=[0, 1],
        yaxis_title="Accuracy",
        xaxis_title=""
    )

    return kpi_cards, income_fig, repay_fig, score_fig, model_fig


def create_kpi_card(title, value, icon, color):
    return html.Div([
        html.Div([
            html.Span(icon, style={"fontSize": "32px"}),
        ], style={"marginBottom": "10px"}),
        html.Div(value, style={
            "fontSize": "28px",
            "fontWeight": "700",
            "color": color,
            "marginBottom": "5px"
        }),
        html.Div(title, style={
            "fontSize": "13px",
            "color": "#666",
            "fontWeight": "500",
            "textTransform": "uppercase",
            "letterSpacing": "0.5px"
        })
    ], style={
        "flex": "1",
        "background": "white",
        "borderRadius": "8px",
        "padding": "20px",
        "textAlign": "center",
        "boxShadow": "0 2px 4px rgba(0,0,0,0.08)",
        "border": f"2px solid {color}20"
    })

if __name__ == "__main__":
    app.run(debug=False, port=8050)