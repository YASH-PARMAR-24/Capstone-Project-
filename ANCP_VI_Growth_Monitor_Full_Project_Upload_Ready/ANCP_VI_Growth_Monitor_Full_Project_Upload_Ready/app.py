from __future__ import annotations

"""ANCP | VI Growth Monitor — dark-mode telecom analytics prototype."""

from pathlib import Path
from datetime import datetime
import json
import os
import shutil
import warnings

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    mean_absolute_error, mean_squared_error, r2_score,
    confusion_matrix,
)

try:
    from xgboost import XGBClassifier, XGBRegressor
    XGBOOST_AVAILABLE = True
except Exception:
    XGBClassifier = XGBRegressor = None
    XGBOOST_AVAILABLE = False

from trai_pdf_extractor import extract_trai_pdf, TRAIExtractionError
from trai_model_update import compare_with_workbook, build_model_input_rows, stage_trai_report_sequence

warnings.filterwarnings("ignore", category=UserWarning)

# -----------------------------------------------------------------------------
# Paths and project constants
# -----------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
DATA_PATH = APP_DIR / "vi_focused_dataset.xlsx"
MODEL_PATH = APP_DIR / "ANCP_model_bundle.joblib"
HISTORY_PATH = APP_DIR / "historical_test_predictions.csv"
MODEL_RESULTS_PATH = APP_DIR / "ANCP_model_selection_results.csv"
BACKUP_DIR = APP_DIR / "data_backups"
DECLINE_THRESHOLD = -1.0
CLASS_TARGET = "target_vi_significant_loss_next_month"
REG_TARGET = "target_vi_net_add_pct_next_month"
RANDOM_STATE = 42

# Representative map anchors for the 22 TRAI Licensed Service Areas.
# These are selection markers, not official LSA boundary polygons.
CIRCLE_MAP_LOCATIONS = {
    "Andhra Pradesh": (17.3850, 78.4867), "Assam": (26.1445, 91.7362),
    "Bihar": (25.5941, 85.1376), "Delhi": (28.6139, 77.2090),
    "Gujarat": (23.0225, 72.5714), "Haryana": (28.4595, 77.0266),
    "Himachal Pradesh": (31.1048, 77.1734), "J&K": (34.0837, 74.7973),
    "Karnataka": (12.9716, 77.5946), "Kerala": (10.8505, 76.2711),
    "Kolkata": (22.5726, 88.3639), "Madhya Pradesh": (23.2599, 77.4126),
    "Maharashtra": (21.1458, 79.0882), "Mumbai": (19.0760, 72.8777),
    "North East": (25.5788, 91.8933), "Odisha": (20.2961, 85.8245),
    "Punjab": (30.7333, 76.7794), "Rajasthan": (26.9124, 75.7873),
    "Tamil Nadu": (13.0827, 80.2707), "UP East": (26.8467, 80.9462),
    "UP West": (28.9845, 77.7064), "West Bengal": (24.5, 87.0),
}

# -----------------------------------------------------------------------------
# Page configuration and dark styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="VI Growth Monitor | ANCP",
    page_icon="📶",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      :root { color-scheme: dark; }
      html, body, [data-testid="stAppViewContainer"],
      [data-testid="stHeader"], [data-testid="stToolbar"] {
        background: #0b1220 !important; color: #e5edf7 !important;
      }
      [data-testid="stSidebar"] {
        background: #101a2b !important;
        border-right: 1px solid #26354b !important;
      }
      [data-testid="stSidebar"] * { color: #dce6f4; }
      .block-container { padding-top: 1.35rem; padding-bottom: 2.2rem; max-width: 1500px; }
      h1, h2, h3, h4 { color: #f2f6fc !important; letter-spacing: -0.02em; }
      p, li, label, [data-testid="stMarkdownContainer"] { color: #d3deec; }
      [data-testid="stMetric"] {
        background: linear-gradient(145deg, #15243a, #111d30) !important;
        border: 1px solid #2b405c !important; border-radius: 13px !important;
        padding: .85rem 1rem !important;
      }
      [data-testid="stMetricLabel"] { color: #9fb3cc !important; }
      [data-testid="stMetricValue"] { color: #f5f8fc !important; }
      [data-testid="stMetricDelta"] { color: #a8c8e8 !important; }
      [data-testid="stDataFrame"], [data-testid="stTable"] {
        border: 1px solid #2a3b54; border-radius: 10px; overflow: hidden;
      }
      div[data-baseweb="select"] > div, div[data-baseweb="input"] > div,
      div[data-baseweb="textarea"] > div {
        background: #142238 !important; border-color: #334a67 !important;
      }
      input, textarea { color: #f1f5f9 !important; }
      button[kind="primary"] {
        background: linear-gradient(90deg, #0e7490, #0f9b8e) !important;
        border: 0 !important; color: white !important; border-radius: 9px !important;
      }
      button[kind="secondary"] {
        background: #1a2a42 !important; border: 1px solid #344b69 !important;
        color: #e5edf7 !important; border-radius: 9px !important;
      }
      .hero {
        padding: 1.35rem 1.5rem; border-radius: 17px; margin-bottom: 1.15rem;
        background: linear-gradient(115deg, #10223a 0%, #123b5b 56%, #075e63 100%);
        border: 1px solid #285371; box-shadow: 0 12px 30px rgba(0,0,0,.22);
      }
      .hero h1 { color: #ffffff !important; margin: 0 0 .35rem 0; font-size: 2.05rem; }
      .hero p { color: #d5e8f2 !important; margin: 0; font-size: 1rem; }
      .eyebrow { color: #6ee7d1; text-transform: uppercase; letter-spacing: .12em;
                 font-size: .74rem; font-weight: 700; margin-bottom: .35rem; }
      .panel {
        background: #111e31; border: 1px solid #293e58; border-radius: 13px;
        padding: 1rem 1.1rem; margin: .4rem 0 .8rem 0;
      }
      .note {
        background: #2b2414; border-left: 4px solid #e4a83c; color: #f5dfad;
        padding: .85rem 1rem; border-radius: 7px; margin: .5rem 0 1rem 0;
      }
      .success-note {
        background: #102b29; border-left: 4px solid #27b39a; color: #b9f3e6;
        padding: .85rem 1rem; border-radius: 7px; margin: .5rem 0 1rem 0;
      }
      .muted { color: #9cafc5 !important; font-size: .88rem; }
      .stTabs [data-baseweb="tab-list"] { gap: .4rem; }
      .stTabs [data-baseweb="tab"] { background: #132238; border-radius: 8px 8px 0 0; }
      hr { border-color: #293d57 !important; }
      [data-testid="stExpander"] { background: #111e31; border: 1px solid #2b405a; border-radius: 10px; }
      .small-kicker { color: #9fb3cc; font-size: .8rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Data loading and reusable logic
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_dataset(path: str, modified: float) -> pd.DataFrame:
    data = pd.read_excel(path)
    required = {
        "circle", "report_month", "vi_curr", "vi_net_add_pct",
        "vi_share_curr_pct", "vi_vlr_pct", CLASS_TARGET, REG_TARGET,
    }
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError(f"Workbook is missing required columns: {missing}")
    data["report_month"] = pd.to_datetime(data["report_month"], errors="coerce")
    data = data.dropna(subset=["circle", "report_month"]).copy()
    data["report_month"] = data["report_month"].dt.to_period("M").dt.to_timestamp()
    data = data.sort_values(["report_month", "circle"]).reset_index(drop=True)
    return data


@st.cache_resource(show_spinner=False)
def load_model_bundle(path: str, modified: float):
    return joblib.load(path)


def load_project_files():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH.name}")
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model bundle not found: {MODEL_PATH.name}")
    data = load_dataset(str(DATA_PATH), DATA_PATH.stat().st_mtime)
    bundle = load_model_bundle(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
    return data, bundle


def month_label(value) -> str:
    return pd.Timestamp(value).strftime("%b %Y")


def style_plot(fig, height: int = 420):
    """Apply the app's dark theme consistently to Plotly charts and maps.

    This helper is used by every chart in the dashboard, including the
    India circle-selector map. Keeping it in one place prevents a missing
    helper from stopping the map page from rendering.
    """
    fig.update_layout(
        template="plotly_dark",
        height=int(height),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#111e31",
        font={"color": "#dce6f4", "family": "Arial, sans-serif", "size": 12},
        title_font={"color": "#f2f6fc", "size": 16},
        legend={
            "bgcolor": "rgba(17,30,49,0.75)",
            "bordercolor": "#293e58",
            "borderwidth": 0,
            "font": {"color": "#dce6f4"},
        },
        hoverlabel={
            "bgcolor": "#142238",
            "bordercolor": "#425875",
            "font": {"color": "#f2f6fc"},
        },
        margin={"l": 48, "r": 28, "t": 62, "b": 48},
    )
    # These settings affect Cartesian plots. Geo maps retain their own
    # geographic styling from update_geos().
    fig.update_xaxes(
        gridcolor="#293d57",
        zerolinecolor="#53657c",
        linecolor="#53657c",
        tickfont={"color": "#c6d4e5"},
        title_font={"color": "#dce6f4"},
    )
    fig.update_yaxes(
        gridcolor="#293d57",
        zerolinecolor="#53657c",
        linecolor="#53657c",
        tickfont={"color": "#c6d4e5"},
        title_font={"color": "#dce6f4"},
    )
    return fig


def next_month(value) -> pd.Timestamp:
    return pd.Timestamp(value).to_period("M").to_timestamp() + pd.offsets.MonthBegin(1)


def get_latest_forecast(data: pd.DataFrame, bundle: dict, horizon: int = 1) -> pd.DataFrame:
    latest = data["report_month"].max()
    current = data.loc[data["report_month"].eq(latest)].copy()
    features = list(bundle["features"])
    missing = [c for c in features if c not in current.columns]
    if missing:
        raise ValueError(f"Latest rows are missing model inputs: {missing}")
    x = current[features]
    if horizon == 1:
        classifier = bundle["classification_model"]
        regressor = bundle["regression_model"]
    else:
        horizon_bundle = bundle.get("horizon_models", {}).get(str(int(horizon)))
        if not horizon_bundle:
            raise ValueError(
                f"M+{horizon} models have not been trained yet. Open Model Selection & Evaluation and train the selected models."
            )
        classifier = horizon_bundle["classification_model"]
        regressor = horizon_bundle["regression_model"]
    output_cols = [c for c in ["circle", "report_month", "vi_curr", "vi_share_curr_pct", "vi_vlr_pct", "vi_net_add_pct"] if c in current.columns]
    out = current[output_cols].copy()
    out["predicted_significant_decline"] = classifier.predict(x).astype(int)
    if hasattr(classifier, "predict_proba"):
        out["classifier_risk_score"] = classifier.predict_proba(x)[:, 1]
    elif hasattr(classifier, "decision_function"):
        raw = classifier.decision_function(x)
        out["classifier_risk_score"] = 1 / (1 + np.exp(-np.clip(raw, -30, 30)))
    else:
        out["classifier_risk_score"] = np.nan
    out["predicted_net_add_pct"] = regressor.predict(x).astype(float)
    out["estimated_net_subscriber_change"] = out["vi_curr"] * out["predicted_net_add_pct"] / 100.0
    out["estimated_net_subscriber_loss"] = (-out["estimated_net_subscriber_change"]).clip(lower=0)

    cls = out["predicted_significant_decline"].eq(1)
    reg = out["predicted_net_add_pct"].lt(DECLINE_THRESHOLD)
    out["priority_tier"] = np.select(
        [cls & reg, cls & ~reg, ~cls & reg],
        ["Priority 1 • Both models", "Priority 2 • Classifier only", "Priority 2 • Regression only"],
        default="Priority 3 • Monitor",
    )
    out["forecast_month"] = latest + pd.DateOffset(months=int(horizon))
    out["forecast_horizon"] = int(horizon)
    return out.sort_values(
        ["estimated_net_subscriber_loss", "predicted_net_add_pct"],
        ascending=[False, True],
    ).reset_index(drop=True)


def classify_growth(value: float) -> str:
    if value < DECLINE_THRESHOLD:
        return "Below −1%"
    if value < 0:
        return "Negative, but above threshold"
    return "Positive growth"


def sort_forecast_by_priority(forecast: pd.DataFrame) -> pd.DataFrame:
    """Sort forecast rows P1 -> P2 -> P3, then by largest estimated loss.

    The sort is stable. Within the same priority and equal estimated loss,
    more negative predicted growth appears first.
    """
    if forecast.empty:
        return forecast.copy().reset_index(drop=True)

    result = forecast.copy()
    priority_text = result["priority_tier"].fillna("").astype(str)
    result["_priority_order"] = np.select(
        [
            priority_text.str.startswith("Priority 1"),
            priority_text.str.startswith("Priority 2"),
            priority_text.str.startswith("Priority 3"),
        ],
        [1, 2, 3],
        default=4,
    )
    if "estimated_net_subscriber_loss" not in result.columns:
        change = pd.to_numeric(result["estimated_net_subscriber_change"], errors="coerce")
        result["estimated_net_subscriber_loss"] = (-change).clip(lower=0)
    result["_estimated_loss_sort"] = pd.to_numeric(
        result["estimated_net_subscriber_loss"], errors="coerce"
    ).fillna(0)
    result["_predicted_growth_sort"] = pd.to_numeric(
        result["predicted_net_add_pct"], errors="coerce"
    ).fillna(0)
    result = result.sort_values(
        ["_priority_order", "_estimated_loss_sort", "_predicted_growth_sort"],
        ascending=[True, False, True],
        kind="mergesort",
    )
    return result.drop(
        columns=["_priority_order", "_estimated_loss_sort", "_predicted_growth_sort"]
    ).reset_index(drop=True)


def prediction_display(predictions: pd.DataFrame) -> pd.DataFrame:
    """Create a consistent, human-readable table for one or more forecasts."""
    if predictions.empty:
        return pd.DataFrame(
            columns=[
                "Telecom circle", "Classifier alert (1 = Yes)",
                "Classifier risk score", "Predicted VI growth (%)",
                "Estimated net change (subs)", "Estimated subscriber loss (subs)",
                "Review priority",
            ]
        )

    display_columns = {
        "circle": "Telecom circle",
        "predicted_significant_decline": "Classifier alert (1 = Yes)",
        "classifier_risk_score": "Classifier risk score",
        "predicted_net_add_pct": "Predicted VI growth (%)",
        "estimated_net_subscriber_change": "Estimated net change (subs)",
        "estimated_net_subscriber_loss": "Estimated subscriber loss (subs)",
        "priority_tier": "Review priority",
    }
    available = [column for column in display_columns if column in predictions.columns]
    return predictions[available].copy().rename(columns=display_columns).reset_index(drop=True)


def selected_circle_from_event(event) -> str | None:
    """Extract the selected circle name from a Streamlit Plotly chart event.

    Supports Streamlit ChartState objects and dictionary-shaped events. The map
    stores the circle name as the first value in each point's customdata.
    """
    if event is None:
        return None

    selection = getattr(event, "selection", None)
    if selection is None and isinstance(event, dict):
        selection = event.get("selection", event)

    points = getattr(selection, "points", None)
    if points is None and isinstance(selection, dict):
        points = selection.get("points", [])

    for point in points or []:
        if not isinstance(point, dict):
            try:
                point = dict(point)
            except Exception:
                continue

        custom = point.get("customdata", point.get("custom_data"))
        if isinstance(custom, (list, tuple, np.ndarray)):
            if len(custom) and custom[0] is not None:
                return str(custom[0])
        elif isinstance(custom, str) and custom.strip():
            return custom.strip()

        # Defensive fallbacks for event payloads from different Plotly versions.
        for key in ("hovertext", "text", "label"):
            candidate = point.get(key)
            if isinstance(candidate, str) and candidate.strip():
                return candidate.strip()

    return None


def make_model_preprocessor(x: pd.DataFrame) -> ColumnTransformer:
    categorical = x.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numeric = [c for c in x.columns if c not in categorical]
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer(
        [("num", numeric_pipeline, numeric), ("cat", categorical_pipeline, categorical)],
        remainder="drop",
    )


def classifier_choices() -> list[str]:
    names = ["Logistic Regression", "Decision Tree", "Random Forest"]
    if XGBOOST_AVAILABLE:
        names.append("XGBoost")
    return names


def regressor_choices() -> list[str]:
    names = ["Linear Regression", "Decision Tree Regressor", "Random Forest Regressor"]
    if XGBOOST_AVAILABLE:
        names.append("XGBoost Regressor")
    return names


def make_classifier(name: str):
    if name == "Logistic Regression":
        return LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0, random_state=RANDOM_STATE)
    if name == "Decision Tree":
        return DecisionTreeClassifier(max_depth=5, min_samples_leaf=5, class_weight="balanced", random_state=RANDOM_STATE)
    if name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=300, max_depth=6, min_samples_leaf=3,
            class_weight="balanced_subsample", n_jobs=-1, random_state=RANDOM_STATE,
        )
    if name == "XGBoost" and XGBOOST_AVAILABLE:
        return XGBClassifier(
            random_state=RANDOM_STATE, eval_metric="logloss", n_estimators=200,
            learning_rate=0.05, max_depth=2, min_child_weight=1,
            subsample=0.9, colsample_bytree=0.9, n_jobs=-1,
        )
    raise ValueError(f"Unknown or unavailable classifier: {name}")


def make_regressor(name: str):
    if name == "Linear Regression":
        return LinearRegression()
    if name == "Decision Tree Regressor":
        return DecisionTreeRegressor(max_depth=5, min_samples_leaf=5, random_state=RANDOM_STATE)
    if name == "Random Forest Regressor":
        return RandomForestRegressor(
            n_estimators=300, max_depth=7, min_samples_leaf=3,
            n_jobs=-1, random_state=RANDOM_STATE,
        )
    if name == "XGBoost Regressor" and XGBOOST_AVAILABLE:
        return XGBRegressor(
            random_state=RANDOM_STATE, objective="reg:squarederror", n_estimators=200,
            learning_rate=0.05, max_depth=2, min_child_weight=1,
            subsample=0.9, colsample_bytree=0.9, n_jobs=-1,
        )
    raise ValueError(f"Unknown or unavailable regressor: {name}")


def chronological_split(model_df: pd.DataFrame):
    months = np.array(sorted(model_df["report_month"].dropna().unique()))
    if len(months) < 15:
        raise ValueError("At least 15 labelled reporting months are required for the chronological split.")
    n_train = int(np.floor(len(months) * 0.60))
    n_val = int(np.floor(len(months) * 0.20))
    val_start = n_train + 1  # one-month purge
    val_end = val_start + n_val
    test_start = val_end + 1  # one-month purge
    if test_start >= len(months):
        raise ValueError("Not enough months remain after chronological purge gaps.")
    train_months = months[:n_train]
    val_months = months[val_start:val_end]
    test_months = months[test_start:]
    masks = [model_df["report_month"].isin(m) for m in (train_months, val_months, test_months)]
    return masks, train_months, val_months, test_months


def prepare_training_data(data: pd.DataFrame, features: list[str]):
    required = [CLASS_TARGET, REG_TARGET, "report_month"] + list(features)
    missing = [c for c in required if c not in data.columns]
    if missing:
        raise ValueError(f"Cannot train; missing fields: {missing}")
    model_df = data.dropna(subset=[CLASS_TARGET, REG_TARGET]).copy()
    model_df[CLASS_TARGET] = pd.to_numeric(model_df[CLASS_TARGET], errors="coerce")
    model_df[REG_TARGET] = pd.to_numeric(model_df[REG_TARGET], errors="coerce")
    model_df = model_df.dropna(subset=[CLASS_TARGET, REG_TARGET])
    model_df["report_month"] = pd.to_datetime(model_df["report_month"])
    model_df = model_df.sort_values(["report_month", "circle"]).reset_index(drop=True)
    expected = (model_df[REG_TARGET] < DECLINE_THRESHOLD).astype(int)
    supplied = model_df[CLASS_TARGET].astype(int)
    if not np.array_equal(expected.to_numpy(), supplied.to_numpy()):
        raise ValueError("Target labels do not match the agreed rule: M+1 VI net-add growth < −1.0%.")
    model_df[CLASS_TARGET] = supplied
    return model_df


def evaluate_classifier(y_true, pred, probability=None) -> dict:
    result = {
        "Accuracy": accuracy_score(y_true, pred),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred, zero_division=0),
        "F1": f1_score(y_true, pred, zero_division=0),
    }
    if probability is not None and len(np.unique(y_true)) > 1:
        result["ROC-AUC"] = roc_auc_score(y_true, probability)
        result["PR-AUC"] = average_precision_score(y_true, probability)
    else:
        result["ROC-AUC"] = np.nan
        result["PR-AUC"] = np.nan
    return result


def evaluate_regressor(y_true, pred) -> dict:
    return {
        "MAE (pp)": mean_absolute_error(y_true, pred),
        "RMSE (pp)": mean_squared_error(y_true, pred) ** 0.5,
        "R²": r2_score(y_true, pred),
    }


def fit_pipeline(x_train, y_train, estimator):
    pipeline = Pipeline([
        ("prep", make_model_preprocessor(x_train)),
        ("model", estimator),
    ])
    pipeline.fit(x_train, y_train)
    return pipeline


def model_comparison(data: pd.DataFrame, features: list[str]):
    model_df = prepare_training_data(data, features)
    (train_mask, val_mask, test_mask), train_months, val_months, test_months = chronological_split(model_df)
    x = model_df[features]
    yc = model_df[CLASS_TARGET].astype(int)
    yr = model_df[REG_TARGET].astype(float)
    x_train, x_val = x.loc[train_mask], x.loc[val_mask]
    yc_train, yc_val = yc.loc[train_mask], yc.loc[val_mask]
    yr_train, yr_val = yr.loc[train_mask], yr.loc[val_mask]

    class_results = []
    for name in classifier_choices():
        model = fit_pipeline(x_train, yc_train, make_classifier(name))
        pred = model.predict(x_val)
        prob = model.predict_proba(x_val)[:, 1] if hasattr(model, "predict_proba") else None
        metrics = evaluate_classifier(yc_val, pred, prob)
        class_results.append({"Algorithm": name, **metrics})

    reg_results = []
    for name in regressor_choices():
        model = fit_pipeline(x_train, yr_train, make_regressor(name))
        pred = model.predict(x_val)
        metrics = evaluate_regressor(yr_val, pred)
        reg_results.append({"Algorithm": name, **metrics})

    return (
        pd.DataFrame(class_results).sort_values("F1", ascending=False),
        pd.DataFrame(reg_results).sort_values("MAE (pp)", ascending=True),
        {
            "train_months": train_months,
            "validation_months": val_months,
            "test_months": test_months,
            "rows": len(model_df),
            "labelled_months": model_df["report_month"].nunique(),
        },
    )


def train_deploy_selected(data: pd.DataFrame, old_bundle: dict, class_name: str, reg_name: str):
    """Select on validation, report once on test, then refit on all labelled rows.

    The stored production models are fitted on all rows whose next-month outcomes
    are known. The holdout results are calculated before this final refit.
    """
    features = list(old_bundle["features"])
    model_df = prepare_training_data(data, features)
    (train_mask, val_mask, test_mask), train_months, val_months, test_months = chronological_split(model_df)
    x = model_df[features]
    yc = model_df[CLASS_TARGET].astype(int)
    yr = model_df[REG_TARGET].astype(float)
    x_train, x_val, x_test = x.loc[train_mask], x.loc[val_mask], x.loc[test_mask]
    yc_train, yc_val, yc_test = yc.loc[train_mask], yc.loc[val_mask], yc.loc[test_mask]
    yr_train, yr_val, yr_test = yr.loc[train_mask], yr.loc[val_mask], yr.loc[test_mask]

    class_val_model = fit_pipeline(x_train, yc_train, make_classifier(class_name))
    class_val_pred = class_val_model.predict(x_val)
    class_val_prob = class_val_model.predict_proba(x_val)[:, 1] if hasattr(class_val_model, "predict_proba") else None
    class_val_metrics = evaluate_classifier(yc_val, class_val_pred, class_val_prob)

    reg_val_model = fit_pipeline(x_train, yr_train, make_regressor(reg_name))
    reg_val_pred = reg_val_model.predict(x_val)
    reg_val_metrics = evaluate_regressor(yr_val, reg_val_pred)

    # Final chronological holdout evaluation: fit on train + validation only.
    tv_mask = train_mask | val_mask
    x_tv = x.loc[tv_mask]
    yc_tv, yr_tv = yc.loc[tv_mask], yr.loc[tv_mask]
    class_test_model = fit_pipeline(x_tv, yc_tv, make_classifier(class_name))
    class_test_pred = class_test_model.predict(x_test)
    class_test_prob = class_test_model.predict_proba(x_test)[:, 1] if hasattr(class_test_model, "predict_proba") else None
    class_test_metrics = evaluate_classifier(yc_test, class_test_pred, class_test_prob)
    class_cm = confusion_matrix(yc_test, class_test_pred, labels=[0, 1])

    reg_test_model = fit_pipeline(x_tv, yr_tv, make_regressor(reg_name))
    reg_test_pred = reg_test_model.predict(x_test)
    reg_test_metrics = evaluate_regressor(yr_test, reg_test_pred)

    # Refit selected algorithms on all labelled history for next-month scoring.
    class_production = fit_pipeline(x, yc, make_classifier(class_name))
    reg_production = fit_pipeline(x, yr, make_regressor(reg_name))

    new_bundle = dict(old_bundle)
    new_bundle.update({
        "classification_model": class_production,
        "regression_model": reg_production,
        "selected_classification_name": class_name,
        "selected_regression_name": reg_name,
        "model_trained_at": datetime.now().isoformat(timespec="seconds"),
        "model_training_rows": int(len(model_df)),
        "model_training_months": int(model_df["report_month"].nunique()),
        "model_data_end": pd.Timestamp(model_df["report_month"].max()).isoformat(),
        "source_data_end": pd.Timestamp(data["report_month"].max()).isoformat(),
        "classification_threshold_pct": DECLINE_THRESHOLD,
        "validation_metrics": {"classification": class_val_metrics, "regression": reg_val_metrics},
        "test_metrics": {"classification": class_test_metrics, "regression": reg_test_metrics},
        "test_confusion_matrix": class_cm.tolist(),
        "train_months": [str(pd.Timestamp(v).date()) for v in train_months],
        "validation_months": [str(pd.Timestamp(v).date()) for v in val_months],
        "test_months": [str(pd.Timestamp(v).date()) for v in test_months],
    })
    details = {
        "validation_classification": class_val_metrics,
        "validation_regression": reg_val_metrics,
        "test_classification": class_test_metrics,
        "test_regression": reg_test_metrics,
        "confusion_matrix": class_cm,
        "train_start": train_months[0], "train_end": train_months[-1],
        "validation_start": val_months[0], "validation_end": val_months[-1],
        "test_start": test_months[0], "test_end": test_months[-1],
        "training_rows": len(model_df), "training_months": model_df["report_month"].nunique(),
        "test_positive_events": int(yc_test.sum()),
        "test_rows": int(len(yc_test)),
    }
    return new_bundle, details



def make_direct_horizon_dataset(data: pd.DataFrame, features: list[str], horizon: int) -> pd.DataFrame:
    """Pair feature month t with actual VI net-add growth at t+horizon."""
    base = data.copy()
    base["report_month"] = pd.to_datetime(base["report_month"]).dt.to_period("M").dt.to_timestamp()
    target = base[["circle", "report_month", "vi_net_add_pct"]].copy()
    target = target.rename(columns={"report_month": "target_month", "vi_net_add_pct": "horizon_target_pct"})
    base["target_month"] = base["report_month"] + pd.DateOffset(months=int(horizon))
    model_df = base.merge(target, on=["circle", "target_month"], how="left", validate="one_to_one")
    model_df["horizon_target_pct"] = pd.to_numeric(model_df["horizon_target_pct"], errors="coerce")
    model_df = model_df.dropna(subset=["horizon_target_pct"]).copy()
    if model_df.empty:
        raise ValueError(f"Not enough known outcomes to build M+{horizon} training data.")
    model_df["horizon_class"] = (model_df["horizon_target_pct"] < DECLINE_THRESHOLD).astype(int)
    missing = [c for c in features if c not in model_df.columns]
    if missing:
        raise ValueError(f"M+{horizon} data is missing model inputs: {missing}")
    model_df = model_df.sort_values(["report_month", "circle"]).reset_index(drop=True)
    return model_df


def direct_horizon_split(model_df: pd.DataFrame, horizon: int):
    """Chronological split with an h-month purge between feature-month blocks."""
    months = np.array(sorted(pd.to_datetime(model_df["report_month"]).unique()))
    if len(months) < 30:
        raise ValueError(f"M+{horizon} requires at least 30 labelled feature months; found {len(months)}.")
    n_train = max(18, int(np.floor(len(months) * 0.50)))
    n_val = max(6, int(np.floor(len(months) * 0.15)))
    val_start = n_train + int(horizon)
    val_end = val_start + n_val
    test_start = val_end + int(horizon)
    if test_start >= len(months):
        raise ValueError(f"Not enough months remain for an M+{horizon} test after purge gaps.")
    train_months = months[:n_train]
    val_months = months[val_start:val_end]
    test_months = months[test_start:]
    masks = [model_df["report_month"].isin(m) for m in (train_months, val_months, test_months)]
    return masks, train_months, val_months, test_months


def train_direct_horizon(data: pd.DataFrame, features: list[str], horizon: int, class_name: str, reg_name: str):
    """Train/evaluate a separate direct-horizon model for M+2 or M+3."""
    model_df = make_direct_horizon_dataset(data, features, horizon)
    (train_mask, val_mask, test_mask), train_months, val_months, test_months = direct_horizon_split(model_df, horizon)
    x = model_df[features]
    yc = model_df["horizon_class"].astype(int)
    yr = model_df["horizon_target_pct"].astype(float)
    if yc.loc[train_mask].nunique() < 2:
        raise ValueError(f"M+{horizon} training data contains only one classification class.")
    if yc.loc[val_mask].nunique() < 2:
        raise ValueError(f"M+{horizon} validation data contains only one class; F1/recall comparison would be unreliable.")

    x_train, x_val, x_test = x.loc[train_mask], x.loc[val_mask], x.loc[test_mask]
    yc_train, yc_val, yc_test = yc.loc[train_mask], yc.loc[val_mask], yc.loc[test_mask]
    yr_train, yr_val, yr_test = yr.loc[train_mask], yr.loc[val_mask], yr.loc[test_mask]

    class_val_model = fit_pipeline(x_train, yc_train, make_classifier(class_name))
    class_val_pred = class_val_model.predict(x_val)
    class_val_prob = class_val_model.predict_proba(x_val)[:, 1] if hasattr(class_val_model, "predict_proba") else None
    class_val_metrics = evaluate_classifier(yc_val, class_val_pred, class_val_prob)
    reg_val_model = fit_pipeline(x_train, yr_train, make_regressor(reg_name))
    reg_val_metrics = evaluate_regressor(yr_val, reg_val_model.predict(x_val))

    train_val = train_mask | val_mask
    class_test_model = fit_pipeline(x.loc[train_val], yc.loc[train_val], make_classifier(class_name))
    class_test_pred = class_test_model.predict(x_test)
    class_test_prob = class_test_model.predict_proba(x_test)[:, 1] if hasattr(class_test_model, "predict_proba") else None
    class_test_metrics = evaluate_classifier(yc_test, class_test_pred, class_test_prob)
    reg_test_model = fit_pipeline(x.loc[train_val], yr.loc[train_val], make_regressor(reg_name))
    reg_test_metrics = evaluate_regressor(yr_test, reg_test_model.predict(x_test))

    # Final production fit only uses outcomes that are already known for this horizon.
    class_production = fit_pipeline(x, yc, make_classifier(class_name))
    reg_production = fit_pipeline(x, yr, make_regressor(reg_name))
    horizon_bundle = {
        "classification_model": class_production,
        "regression_model": reg_production,
        "selected_classification_name": class_name,
        "selected_regression_name": reg_name,
        "horizon": int(horizon),
        "feature_data_end": pd.Timestamp(model_df["report_month"].max()).isoformat(),
        "target_data_end": (pd.Timestamp(model_df["report_month"].max()) + pd.DateOffset(months=horizon)).isoformat(),
        "source_data_end": pd.Timestamp(data["report_month"].max()).isoformat(),
        "validation_metrics": {"classification": class_val_metrics, "regression": reg_val_metrics},
        "test_metrics": {"classification": class_test_metrics, "regression": reg_test_metrics},
        "training_rows": int(len(model_df)),
        "training_months": int(model_df["report_month"].nunique()),
        "validation_rows": int(val_mask.sum()),
        "test_rows": int(test_mask.sum()),
    }
    details = {
        "horizon": int(horizon),
        "validation_classification": class_val_metrics,
        "validation_regression": reg_val_metrics,
        "test_classification": class_test_metrics,
        "test_regression": reg_test_metrics,
        "train_start": train_months[0], "train_end": train_months[-1],
        "validation_start": val_months[0], "validation_end": val_months[-1],
        "test_start": test_months[0], "test_end": test_months[-1],
        "training_rows": int(len(model_df)),
        "validation_rows": int(val_mask.sum()),
        "test_rows": int(test_mask.sum()),
        "test_positive_events": int(yc_test.sum()),
    }
    return horizon_bundle, details

def write_bundle_atomically(bundle: dict):
    temp_path = MODEL_PATH.with_suffix(".tmp.joblib")
    joblib.dump(bundle, temp_path)
    os.replace(temp_path, MODEL_PATH)
    load_model_bundle.clear()


def save_updated_workbook_batch(history: pd.DataFrame, new_rows: pd.DataFrame) -> tuple[int, Path | None]:
    """Back up and append one or more consecutive months in a single write."""
    if new_rows.empty:
        raise ValueError("There are no new monthly rows to append.")
    base = history.copy()
    base["report_month"] = pd.to_datetime(base["report_month"]).dt.to_period("M").dt.to_timestamp()
    staged = new_rows.copy()
    staged["report_month"] = pd.to_datetime(staged["report_month"]).dt.to_period("M").dt.to_timestamp()
    latest = base["report_month"].max()
    months = sorted(staged["report_month"].unique())
    expected_month = next_month(latest)
    for month in months:
        month = pd.Timestamp(month)
        month_rows = staged.loc[staged["report_month"].eq(month)]
        if month != expected_month:
            raise ValueError(f"Expected {month_label(expected_month)} next; received {month_label(month)}.")
        if len(month_rows) != 22 or month_rows["circle"].nunique() != 22:
            raise ValueError(f"{month_label(month)} must contain exactly one row for each of the 22 circles.")
        expected_month = next_month(month)
    if base.duplicated(["circle", "report_month"]).any():
        raise ValueError("Existing workbook has duplicate circle-month rows. Resolve them before appending.")
    if staged.duplicated(["circle", "report_month"]).any():
        raise ValueError("The staged reports contain duplicate circle-month rows.")

    aligned = pd.DataFrame(index=range(len(staged)), columns=base.columns)
    for col in base.columns:
        if col in staged.columns:
            aligned[col] = staged[col].to_numpy()
    aligned["report_month"] = staged["report_month"].to_numpy()
    if "mnp_kind" in aligned.columns:
        aligned["mnp_kind"] = "monthly"

    # Compute descriptive labels for each appended observation.
    rate_cols = ["vi_net_add_pct", "jio_net_add_pct", "airtel_net_add_pct"]
    if "best_growing_operator" in aligned.columns and all(c in aligned.columns for c in rate_cols):
        labels = aligned[rate_cols].rename(columns={
            "vi_net_add_pct": "VI", "jio_net_add_pct": "Jio", "airtel_net_add_pct": "Airtel"
        })
        aligned["best_growing_operator"] = labels.idxmax(axis=1)
    if "vi_loss_this_month" in aligned.columns:
        aligned["vi_loss_this_month"] = (pd.to_numeric(aligned["vi_net_add_pct"], errors="coerce") < 0).astype(int)
    if "vi_significant_loss_this_month" in aligned.columns:
        aligned["vi_significant_loss_this_month"] = (pd.to_numeric(aligned["vi_net_add_pct"], errors="coerce") < DECLINE_THRESHOLD).astype(int)
    if "vi_share_rank_among_big3" in aligned.columns:
        shares = aligned[["vi_share_curr_pct", "jio_share_curr_pct", "airtel_share_curr_pct"]]
        aligned["vi_share_rank_among_big3"] = shares.rank(axis=1, ascending=False, method="min")["vi_share_curr_pct"].astype(int)

    # Newest month has no known next-month outcome. Back-fill each preceding
    # month's M+1 targets wherever the next month's actual report is now present.
    for target_col in [CLASS_TARGET, REG_TARGET, "target_vi_loss_next_month"]:
        if target_col in aligned.columns:
            aligned[target_col] = np.nan

    updated = pd.concat([base, aligned], ignore_index=True, sort=False)
    updated["report_month"] = pd.to_datetime(updated["report_month"]).dt.to_period("M").dt.to_timestamp()
    for month in months:
        month = pd.Timestamp(month)
        previous = month - pd.offsets.MonthBegin(1)
        actual = aligned.loc[aligned["report_month"].eq(month), ["circle", "vi_net_add_pct"]].copy()
        actual["vi_net_add_pct"] = pd.to_numeric(actual["vi_net_add_pct"], errors="coerce")
        lookup = actual.set_index("circle")["vi_net_add_pct"]
        mask = updated["report_month"].eq(previous)
        updated.loc[mask, REG_TARGET] = updated.loc[mask, "circle"].map(lookup)
        if CLASS_TARGET in updated.columns:
            updated.loc[mask, CLASS_TARGET] = (pd.to_numeric(updated.loc[mask, REG_TARGET], errors="coerce") < DECLINE_THRESHOLD).astype(int)
        if "target_vi_loss_next_month" in updated.columns:
            updated.loc[mask, "target_vi_loss_next_month"] = (pd.to_numeric(updated.loc[mask, REG_TARGET], errors="coerce") < 0).astype(int)

    updated = updated.sort_values(["report_month", "circle"]).reset_index(drop=True)
    if updated.duplicated(["circle", "report_month"]).any():
        raise ValueError("Append would create duplicate circle-month rows; workbook was not changed.")

    BACKUP_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = BACKUP_DIR / f"vi_focused_dataset_backup_{stamp}.xlsx"
    shutil.copy2(DATA_PATH, backup_path)
    temp_xlsx = DATA_PATH.with_name(DATA_PATH.stem + ".tmp.xlsx")
    updated.to_excel(temp_xlsx, index=False)
    os.replace(temp_xlsx, DATA_PATH)
    load_dataset.clear()
    return len(updated), backup_path


# -----------------------------------------------------------------------------
# Load files
# -----------------------------------------------------------------------------
try:
    df, bundle = load_project_files()
except Exception as exc:
    st.error(f"Could not load the project files: {exc}")
    st.info("Keep this app.py beside the project workbook, model bundle and TRAI helper files from your project ZIP.")
    st.stop()

latest_month = pd.Timestamp(df["report_month"].max())
first_month = pd.Timestamp(df["report_month"].min())
circles = sorted(df["circle"].dropna().unique().tolist())

# -----------------------------------------------------------------------------
# Simplified four-item navigation
# -----------------------------------------------------------------------------
st.sidebar.markdown("# 📶 VI Growth Monitor")
st.sidebar.caption("ANCP • Circle-level subscriber intelligence")
page = st.sidebar.radio(
    "MAIN MENU",
    ["Project Overview", "Model Selection & Evaluation", "India Map & Circle Analysis", "Update Data"],
    label_visibility="visible",
)
available_horizons = [1] + sorted(int(k) for k in bundle.get("horizon_models", {}).keys() if str(k).isdigit())
forecast_horizon = st.sidebar.selectbox(
    "Forecast horizon",
    available_horizons,
    format_func=lambda h: f"M+{h} • {month_label(latest_month + pd.DateOffset(months=h))}",
    help="M+1 is the next month. M+2 and M+3 use separately trained direct-horizon models.",
    key="forecast_horizon_selector",
)
forecast_month = latest_month + pd.DateOffset(months=int(forecast_horizon))
try:
    latest_forecast = get_latest_forecast(df, bundle, horizon=int(forecast_horizon))
except Exception as exc:
    st.error(f"Could not generate the selected forecast: {exc}")
    st.stop()
model_source_end = bundle.get("source_data_end") or bundle.get("model_data_end")
if model_source_end and pd.Timestamp(model_source_end).to_period("M") < latest_month.to_period("M"):
    st.sidebar.warning(
        f"New data is available through {month_label(latest_month)}, but the saved models were trained "
        f"before that data. Retrain before using updated predictions."
    )
st.sidebar.divider()
st.sidebar.markdown("**Current data**")
st.sidebar.write(f"{month_label(first_month)} – {month_label(latest_month)}")
st.sidebar.write(f"{len(circles)} telecom circles")
st.sidebar.write(f"Forecast: {month_label(forecast_month)} (M+{forecast_horizon})")
st.sidebar.write("Significant decline: below −1.0%")
with st.sidebar.expander("Help & project limits"):
    st.markdown(
        "- Classification predicts whether the selected forecast month's VI net-add growth is below −1.0%.\n"
        "- Regression estimates the selected forecast month's growth percentage.\n"
        "- M+2 and M+3 use separate direct-horizon models, not shifted M+1 outputs.\n"
        "- The newest month has no known next-month target until the following report arrives.\n"
        "- Predictions support analyst review; they do not allocate money or prove campaign impact.\n"
        "- Map points are representative LSA locations, not official circle boundaries."
    )

# -----------------------------------------------------------------------------
# Page 1: Project overview
# -----------------------------------------------------------------------------
if page == "Project Overview":
    st.markdown(
        "<div class='hero'><div class='eyebrow'>ANCP • Telecom analytics prototype</div>"
        "<h1>Vodafone Idea | Growth & Circle Risk Monitor</h1>"
        "<p>Understand where VI is gaining or losing subscribers, compare operators, and review the selected one-, two- or three-month forecast across 22 telecom circles.</p></div>",
        unsafe_allow_html=True,
    )
    if forecast_horizon > 1:
        hmeta = bundle.get("horizon_models", {}).get(str(forecast_horizon), {})
        htest = hmeta.get("test_metrics", {})
        hc = htest.get("classification", {})
        hr = htest.get("regression", {})
        st.info(
            f"Direct M+{forecast_horizon} outlook for {month_label(forecast_month)} using "
            f"{month_label(latest_month)} inputs. Historical holdout F1: {hc.get('F1', float('nan')):.3f}; "
            f"recall: {hc.get('Recall', float('nan')):.3f}; regression MAE: {hr.get('MAE (pp)', float('nan')):.3f} pp. "
            "Longer-horizon predictions are more uncertain and should be used as planning signals."
        )
    st.markdown(
        f"<div class='note'><b>Forecast window:</b> {month_label(latest_month)} inputs → "
        f"{month_label(forecast_month)} prediction (M+{forecast_horizon}). This is the latest month supported by the workbook, "
        "not a live feed.</div>", unsafe_allow_html=True,
    )

    a, b, c, d = st.columns(4)
    a.metric("Circle-month records", f"{len(df):,}")
    b.metric("Telecom circles", f"{len(circles)}")
    c.metric("Reporting months", f"{df['report_month'].nunique()}")
    d.metric("Latest VI subscriber base", f"{df.loc[df.report_month.eq(latest_month), 'vi_curr'].sum()/1e6:,.1f}m")

    p1 = int((latest_forecast["priority_tier"] == "Priority 1 • Both models").sum())
    p2 = int(latest_forecast["priority_tier"].str.startswith("Priority 2").sum())
    neg = int(latest_forecast["predicted_net_add_pct"].lt(0).sum())
    cl = int(latest_forecast["predicted_significant_decline"].sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Classifier alerts", cl, help=f"Predicted {month_label(forecast_month)} growth below −1.0%.")
    c2.metric("Regression below −1%", int(latest_forecast["predicted_net_add_pct"].lt(-1).sum()))
    c3.metric("Negative growth estimates", neg)
    c4.metric("Priority 1 • Both models", p1)

    st.subheader("What is happening across circles?")
    col_a, col_b = st.columns([1.5, 1])
    with col_a:
        op_cols = [c for c in ["vi_net_add_pct", "jio_net_add_pct", "airtel_net_add_pct"] if c in df.columns]
        latest_month_data = df[df["report_month"].eq(latest_month)]
        avg = latest_month_data.groupby("circle")[op_cols].mean().reset_index().melt(
            id_vars="circle", var_name="Operator", value_name="Net-add growth (%)"
        )
        avg["Operator"] = avg["Operator"].map({
            "vi_net_add_pct": "VI", "jio_net_add_pct": "Jio", "airtel_net_add_pct": "Airtel"
        })
        fig = px.bar(avg, x="circle", y="Net-add growth (%)", color="Operator", barmode="group",
                     color_discrete_map={"VI": "#38bdf8", "Jio": "#fb923c", "Airtel": "#4ade80"},
                     title=f"Latest observed net-add growth by circle • {month_label(latest_month)}")
        fig.add_hline(y=0, line_dash="dash", line_color="#9aaec5")
        style_plot(fig, 450)
        fig.update_xaxes(tickangle=-55)
        st.plotly_chart(fig, use_container_width=True)
    with col_b:
        st.markdown("<div class='panel'><b>How to read the forecast</b><br><br>"
                    "<span style='color:#38bdf8'>●</span> <b>Classification:</b> Is growth expected below −1%?<br><br>"
                    "<span style='color:#4ade80'>●</span> <b>Regression:</b> What growth percentage is expected?<br><br>"
                    "<b>Priority 1:</b> Both models signal significant decline.<br>"
                    "<b>Priority 2:</b> Only one model signals it.<br>"
                    "<b>Priority 3:</b> Neither model crosses the threshold.</div>", unsafe_allow_html=True)
        st.metric("Priority 2 • One model flags", p2)
        st.metric("Average predicted VI growth", f"{latest_forecast['predicted_net_add_pct'].mean():.2f}%")

    st.subheader("Circles requiring a closer look")
    # Include every circle with negative predicted growth, plus any classifier
    # alert even if its regression estimate does not fall below zero. This avoids
    # truncating the list at eight rows and keeps classifier-only alerts visible.
    affected_mask = (
        pd.to_numeric(latest_forecast["predicted_net_add_pct"], errors="coerce").lt(0)
        | pd.to_numeric(latest_forecast["predicted_significant_decline"], errors="coerce").eq(1)
    )
    affected_view = sort_forecast_by_priority(latest_forecast.loc[affected_mask])
    st.caption(
        f"Showing all {len(affected_view)} affected circle(s): negative predicted growth "
        "or a classifier significant-decline alert. Ordered Priority 1 → 2 → 3, "
        "then by largest estimated subscriber loss."
    )
    st.dataframe(
        affected_view[["circle", "predicted_significant_decline", "predicted_net_add_pct", "estimated_net_subscriber_change", "priority_tier"]]
        .rename(columns={"circle": "Circle", "predicted_significant_decline": "Classifier flag", "predicted_net_add_pct": "Predicted growth (%)", "estimated_net_subscriber_change": "Estimated net change", "priority_tier": "Review priority"})
        .style.format({"Predicted growth (%)": "{:.2f}%", "Estimated net change": "{:,.0f}"}),
        use_container_width=True, hide_index=True,
    )
    st.caption("Estimated subscriber change = latest VI base × predicted growth %. It is net change, not gross churn.")

    if "selected_classification_name" in bundle:
        st.caption(f"Active algorithms: {bundle['selected_classification_name']} + {bundle['selected_regression_name']}.")
    else:
        st.caption("Active algorithms: the models currently saved in the supplied project model bundle.")

# -----------------------------------------------------------------------------
# Page 2: India map, all-India overview and circle drill-down on one screen
# -----------------------------------------------------------------------------
elif page == "India Map & Circle Analysis":
    st.title("India map & circle analysis")
    st.caption(
        f"Forecast cycle: {month_label(latest_month)} observed data → "
        f"{month_label(forecast_month)} prediction (M+{forecast_horizon}). "
        "Hover over a marker for its KPIs; click a marker or choose a circle below "
        "to open its detailed analysis. Choose All India for the national picture."
    )

    ALL_CIRCLES_LABEL = "All circles — India overview"
    circle_options = [ALL_CIRCLES_LABEL] + circles

    # A new key avoids inheriting an old dropdown value from earlier app versions.
    if "circle_choice_v2" not in st.session_state:
        st.session_state["circle_choice_v2"] = ALL_CIRCLES_LABEL
    if st.session_state.get("circle_choice_v2") not in circle_options:
        st.session_state["circle_choice_v2"] = ALL_CIRCLES_LABEL
    if "last_map_click_v2" not in st.session_state:
        st.session_state["last_map_click_v2"] = None

    map_mode = st.radio(
        "Colour the map by",
        ["Combined review priority", "Classification result", "Regression forecast"],
        horizontal=True,
        key="map_mode_v2",
    )

    map_data = latest_forecast.copy()
    map_data["lat"] = map_data["circle"].map(lambda c: CIRCLE_MAP_LOCATIONS.get(c, (None, None))[0])
    map_data["lon"] = map_data["circle"].map(lambda c: CIRCLE_MAP_LOCATIONS.get(c, (None, None))[1])

    # Human-readable tooltip fields. These make hovering useful without requiring
    # the user to click a marker or open the circle selector.
    map_data["Forecast month"] = month_label(forecast_month)
    map_data["Input month"] = month_label(latest_month)
    map_data["Predicted VI growth (%)"] = pd.to_numeric(
        map_data["predicted_net_add_pct"], errors="coerce"
    )
    map_data["Classifier alert"] = np.where(
        pd.to_numeric(map_data["predicted_significant_decline"], errors="coerce").eq(1),
        "Yes", "No",
    )
    map_data["Classifier score (uncalibrated)"] = pd.to_numeric(
        map_data["classifier_risk_score"], errors="coerce"
    )
    map_data["Estimated net subscriber change"] = pd.to_numeric(
        map_data["estimated_net_subscriber_change"], errors="coerce"
    )
    map_data["Review priority"] = map_data["priority_tier"]
    map_data["Observed VI subscriber base"] = pd.to_numeric(map_data["vi_curr"], errors="coerce")
    map_data["Observed VI growth (%)"] = pd.to_numeric(map_data["vi_net_add_pct"], errors="coerce")
    map_data["Observed VI market share (%)"] = pd.to_numeric(
        map_data["vi_share_curr_pct"], errors="coerce"
    )
    map_data["Observed VI VLR (%)"] = pd.to_numeric(map_data["vi_vlr_pct"], errors="coerce")

    if map_mode == "Classification result":
        map_data["map_label"] = np.where(
            map_data["predicted_significant_decline"].eq(1),
            "Alert: below −1%", "No classifier alert"
        )
        color = "map_label"
        color_map = {"Alert: below −1%": "#fb7185", "No classifier alert": "#38bdf8"}
    elif map_mode == "Regression forecast":
        map_data["map_label"] = map_data["predicted_net_add_pct"].apply(classify_growth)
        color = "map_label"
        color_map = {
            "Below −1%": "#fb7185",
            "Negative, but above threshold": "#fbbf24",
            "Positive growth": "#34d399",
        }
    else:
        map_data["map_label"] = map_data["priority_tier"].str.replace(" • ", " | ", regex=False)
        color = "map_label"
        color_map = {
            "Priority 1 | Both models": "#fb7185",
            "Priority 2 | Classifier only": "#fbbf24",
            "Priority 2 | Regression only": "#fbbf24",
            "Priority 3 | Monitor": "#38bdf8",
        }

    # Permanent labels are hidden to prevent marker-name overlap. Hover shows
    # the circle's forecast KPIs and latest observed VI context.
    fig_map = px.scatter_geo(
        map_data,
        lat="lat", lon="lon", color=color,
        custom_data=["circle"],
        hover_name="circle",
        hover_data={
            "Forecast month": True,
            "Input month": True,
            "Predicted VI growth (%)": ":.2f",
            "Classifier alert": True,
            "Classifier score (uncalibrated)": ":.1%",
            "Estimated net subscriber change": ":,.0f",
            "Review priority": True,
            "Observed VI subscriber base": ":,.0f",
            "Observed VI growth (%)": ":.2f",
            "Observed VI market share (%)": ":.2f",
            "Observed VI VLR (%)": ":.2f",
            "map_label": True,
            "lat": False, "lon": False,
        },
        color_discrete_map=color_map,
        size=np.full(len(map_data), 13), size_max=16,
        projection="mercator",
        title="Hover for circle KPIs • click a marker for detailed analysis",
    )
    fig_map.update_geos(
        scope="asia", showcountries=True, countrycolor="#42556e",
        showland=True, landcolor="#15243a", showocean=True, oceancolor="#0b1220",
        showlakes=True, lakecolor="#0b1220", center={"lat": 22, "lon": 80},
        lataxis_range=[5, 39], lonaxis_range=[66, 100],
    )
    fig_map.update_traces(marker=dict(size=13, line=dict(width=1.2, color="#e5edf7")))
    style_plot(fig_map, 520)
    st.caption(
        "Hover KPIs include predicted growth, classifier alert and score, estimated net change, "
        "review priority, and observed VI base/growth/share/VLR. The classifier score is "
        "uncalibrated and should not be read as a real-world probability."
    )

    # Map is intentionally rendered before the selector so a click can update
    # the selector's session state before Streamlit instantiates the widget.
    try:
        map_event = st.plotly_chart(
            fig_map,
            use_container_width=True,
            on_select="rerun",
            selection_mode="points",
            key="india_circle_map_v2",
        )
        clicked_circle = selected_circle_from_event(map_event)
    except TypeError:
        st.plotly_chart(fig_map, use_container_width=True, key="india_circle_map_v2_static")
        clicked_circle = None
    except Exception:
        clicked_circle = None

    # Fix for the previous bug: the old selectbox key retained its value, so
    # setting an index did not override it after a map click. This new widget
    # key is assigned BEFORE the widget is rendered.
    if clicked_circle in circles:
        if clicked_circle != st.session_state.get("last_map_click_v2"):
            st.session_state["circle_choice_v2"] = clicked_circle
            st.session_state["last_map_click_v2"] = clicked_circle
    else:
        # An empty selection means the user cleared the map selection.
        st.session_state["last_map_click_v2"] = None

    selected_circle = st.selectbox(
        "View",
        circle_options,
        key="circle_choice_v2",
        help="Hover over map markers for quick KPIs. Click a marker or choose a circle here for detailed charts and forecasts.",
    )

    st.divider()
    if selected_circle == ALL_CIRCLES_LABEL:
        latest_inputs = df.loc[df["report_month"].eq(latest_month)].copy()
        total_vi_base = pd.to_numeric(latest_inputs["vi_curr"], errors="coerce").sum()
        predicted_net_change = pd.to_numeric(
            latest_forecast["estimated_net_subscriber_change"], errors="coerce"
        ).sum()
        weighted_growth = (
            predicted_net_change / total_vi_base * 100 if total_vi_base else np.nan
        )
        negative_count = int(latest_forecast["predicted_net_add_pct"].lt(0).sum())
        alert_count = int(latest_forecast["predicted_significant_decline"].eq(1).sum())

        st.subheader("India-wide picture | All 22 circles")
        st.markdown(
            f"<div class='note'><b>Prediction period:</b> {month_label(forecast_month)} "
            f"<span class='muted'>| Input data through {month_label(latest_month)}</span></div>",
            unsafe_allow_html=True,
        )
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("VI subscriber base", f"{total_vi_base:,.0f}")
        k2.metric("Estimated India net change", f"{predicted_net_change:,.0f}")
        k3.metric("Subscriber-weighted predicted growth", f"{weighted_growth:.2f}%")
        k4.metric("Circles with negative estimate", f"{negative_count} / {len(circles)}")
        st.caption(
            f"Classifier alerts for {month_label(forecast_month)}: {alert_count} of {len(circles)}. "
            "The national estimate is weighted by each circle's current VI subscriber base."
        )

        left, right = st.columns([1.25, 1])
        with left:
            all_plot = latest_forecast.sort_values("predicted_net_add_pct")
            fig_all = px.bar(
                all_plot, x="predicted_net_add_pct", y="circle", orientation="h",
                color="predicted_net_add_pct",
                color_continuous_scale=[[0, "#fb7185"], [0.5, "#fbbf24"], [1, "#34d399"]],
                title=f"Predicted VI net-add growth by circle • {month_label(forecast_month)}",
                labels={"predicted_net_add_pct": "Predicted growth (%)", "circle": "Telecom circle"},
            )
            fig_all.add_vline(x=0, line_color="#dbe7f4", line_width=1)
            fig_all.add_vline(x=DECLINE_THRESHOLD, line_color="#fb7185", line_dash="dash",
                              annotation_text="−1% threshold")
            style_plot(fig_all, 650)
            fig_all.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig_all, use_container_width=True)
        with right:
            latest_operator_cols = [
                c for c in ["vi_net_add_pct", "jio_net_add_pct", "airtel_net_add_pct"]
                if c in latest_inputs.columns
            ]
            op_mean = latest_inputs[latest_operator_cols].mean().rename({
                "vi_net_add_pct": "VI", "jio_net_add_pct": "Jio", "airtel_net_add_pct": "Airtel"
            }).rename_axis("Operator").reset_index(name="Average growth (%)")
            fig_ops = px.bar(
                op_mean, x="Operator", y="Average growth (%)", color="Operator",
                color_discrete_map={"VI": "#38bdf8", "Jio": "#fb923c", "Airtel": "#4ade80"},
                title=f"Average observed operator growth • {month_label(latest_month)}",
            )
            fig_ops.add_hline(y=0, line_color="#dbe7f4", line_width=1)
            style_plot(fig_ops, 330)
            st.plotly_chart(fig_ops, use_container_width=True)
            st.markdown(
                "<div class='panel'><b>How to read this view</b><br><br>"
                "• Left of −1%: regression estimates significant decline.<br>"
                "• Between −1% and 0%: negative growth, but above the project threshold.<br>"
                "• Right of 0%: positive growth.<br>"
                "• Classifier alert is shown separately in the table.</div>",
                unsafe_allow_html=True,
            )

        st.subheader(f"All-circle forecast table | Prediction month: {month_label(forecast_month)}")
        # Display every circle, grouped by review priority; within each priority,
        # put the largest estimated absolute subscriber loss first.
        sorted_all_forecast = sort_forecast_by_priority(latest_forecast)
        all_view = sorted_all_forecast[[
            "circle", "predicted_significant_decline", "classifier_risk_score",
            "predicted_net_add_pct", "estimated_net_subscriber_change", "priority_tier",
        ]].copy().rename(columns={
            "circle": "Telecom circle",
            "predicted_significant_decline": "Classifier alert (1 = Yes)",
            "classifier_risk_score": "Classifier score",
            "predicted_net_add_pct": f"Predicted growth • {month_label(forecast_month)} (%)",
            "estimated_net_subscriber_change": "Estimated net subscriber change",
            "priority_tier": "Review priority",
        })
        st.dataframe(
            all_view.style.format({
                "Classifier score": "{:.1%}",
                f"Predicted growth • {month_label(forecast_month)} (%)": "{:.2f}%",
                "Estimated net subscriber change": "{:,.0f}",
            }),
            use_container_width=True, hide_index=True,
        )
        st.caption(
            f"Model inputs: {month_label(latest_month)}. Forecast target month: {month_label(forecast_month)}. "
            "Estimated subscriber change is a net-change approximation, not gross churn."
        )

    else:
        circle_data = df[df["circle"].eq(selected_circle)].sort_values("report_month")
        pred_match = latest_forecast.loc[latest_forecast["circle"].eq(selected_circle)]
        if circle_data.empty or pred_match.empty:
            st.error(f"No data or forecast is available for {selected_circle}.")
        else:
            latest_row = circle_data.iloc[-1]
            pred_row = pred_match.iloc[0]
            st.subheader(f"{selected_circle} | Circle performance")
            st.markdown(
                f"<div class='note'><b>Forecast input month:</b> {month_label(latest_month)} "
                f"→ <b>Predicted month:</b> {month_label(forecast_month)} (M+{forecast_horizon})</div>",
                unsafe_allow_html=True,
            )
            x1, x2, x3, x4, x5 = st.columns(5)
            x1.metric(f"VI base • {month_label(latest_month)}", f"{latest_row['vi_curr']:,.0f}")
            x2.metric(f"VI growth • {month_label(latest_month)}", f"{latest_row['vi_net_add_pct']:.2f}%")
            x3.metric(f"VI share • {month_label(latest_month)}", f"{latest_row['vi_share_curr_pct']:.2f}%")
            x4.metric(f"Predicted growth • {month_label(forecast_month)}", f"{pred_row['predicted_net_add_pct']:.2f}%")
            x5.metric(f"Classifier • {month_label(forecast_month)}", "Yes" if int(pred_row["predicted_significant_decline"]) == 1 else "No")

            left, right = st.columns(2)
            with left:
                growth_cols = ["vi_net_add_pct", "jio_net_add_pct", "airtel_net_add_pct"]
                growth = circle_data[["report_month"] + growth_cols].melt(
                    id_vars="report_month", var_name="Operator", value_name="Growth (%)"
                )
                growth["Operator"] = growth["Operator"].map({
                    "vi_net_add_pct": "VI", "jio_net_add_pct": "Jio", "airtel_net_add_pct": "Airtel"
                })
                fig = px.line(
                    growth, x="report_month", y="Growth (%)", color="Operator", markers=True,
                    color_discrete_map={"VI": "#38bdf8", "Jio": "#fb923c", "Airtel": "#4ade80"},
                    title=f"Observed monthly net-add growth through {month_label(latest_month)}",
                )
                fig.add_hline(y=0, line_dash="dash", line_color="#9aaec5")
                fig.add_hline(y=DECLINE_THRESHOLD, line_dash="dot", line_color="#fb7185",
                              annotation_text="−1% threshold")
                style_plot(fig, 400)
                st.plotly_chart(fig, use_container_width=True)
            with right:
                share_cols = ["vi_share_curr_pct", "jio_share_curr_pct", "airtel_share_curr_pct"]
                share = circle_data[["report_month"] + share_cols].melt(
                    id_vars="report_month", var_name="Operator", value_name="Market share (%)"
                )
                share["Operator"] = share["Operator"].map({
                    "vi_share_curr_pct": "VI", "jio_share_curr_pct": "Jio", "airtel_share_curr_pct": "Airtel"
                })
                fig2 = px.line(
                    share, x="report_month", y="Market share (%)", color="Operator", markers=True,
                    color_discrete_map={"VI": "#38bdf8", "Jio": "#fb923c", "Airtel": "#4ade80"},
                    title=f"Observed market-share trend through {month_label(latest_month)}",
                )
                style_plot(fig2, 400)
                st.plotly_chart(fig2, use_container_width=True)

            st.subheader(f"Model predictions for {month_label(forecast_month)}")
            r1, r2 = st.columns(2)
            with r1:
                st.markdown("**Classification model**")
                st.metric("Significant-decline alert", "Yes" if int(pred_row["predicted_significant_decline"]) else "No")
                if pd.notna(pred_row["classifier_risk_score"]):
                    st.write(f"Model score: **{pred_row['classifier_risk_score']:.1%}**")
                st.caption(
                    f"Predicts whether {month_label(forecast_month)} VI net-add growth is below −1.0%. "
                    "A No result is not a guarantee of safety."
                )
            with r2:
                st.markdown("**Regression model**")
                st.metric(f"Predicted growth • {month_label(forecast_month)}", f"{pred_row['predicted_net_add_pct']:.2f}%")
                st.write(f"Estimated net subscriber change: **{pred_row['estimated_net_subscriber_change']:,.0f}**")
                st.caption("Estimated net change, not a count of gross churn or individual port-outs.")

            st.subheader(f"Circle forecast record | {month_label(forecast_month)}")
            record = prediction_display(pd.DataFrame([pred_row]))
            record.insert(1, "Input month", month_label(latest_month))
            record.insert(2, "Forecast month", month_label(forecast_month))
            record_format = {
                "Classifier risk score": "{:.1%}",
                "Predicted VI growth (%)": "{:.2f}%",
                "Estimated net change (subs)": "{:,.0f}",
                "Estimated subscriber loss (subs)": "{:,.0f}",
            }
            record_format = {k: v for k, v in record_format.items() if k in record.columns}
            st.dataframe(
                record.style.format(record_format),
                use_container_width=True, hide_index=True,
            )
            st.caption(
                f"This prediction uses {month_label(latest_month)} data and forecasts {month_label(forecast_month)} (M+{forecast_horizon}). "
                "The historical charts above show observed data only; the forecast is shown separately."
            )

# -----------------------------------------------------------------------------
# Page 3: Model selection and evaluation
# -----------------------------------------------------------------------------
elif page == "Model Selection & Evaluation":
    st.title("Model selection & evaluation")
    st.caption("Choose algorithms, compare candidates on M+1 validation data, and train separate direct models for M+1, M+2 and M+3.")
    if not XGBOOST_AVAILABLE:
        st.warning("XGBoost is not installed. Install the project requirements to enable XGBoost options.")

    active_c = bundle.get("selected_classification_name", "XGBoost (saved project model)")
    active_r = bundle.get("selected_regression_name", "XGBoost Regressor (saved project model)")
    st.markdown(f"<div class='panel'><b>Currently active models</b><br><br>Classification: <b>{active_c}</b><br>Regression: <b>{active_r}</b><br><span class='muted'>These models currently generate the map and forecast outputs.</span></div>", unsafe_allow_html=True)

    st.subheader("1. Select algorithms")
    a, b = st.columns(2)
    with a:
        class_name = st.selectbox("Classification algorithm", classifier_choices(), index=(classifier_choices().index("XGBoost") if "XGBoost" in classifier_choices() else 0), help="Predicts Yes/No: will VI net-add growth in the selected future month be below −1%?")
        st.caption("Selection target: F1-score. Higher is generally better; precision and recall should also be checked.")
    with b:
        reg_name = st.selectbox("Regression algorithm", regressor_choices(), index=(regressor_choices().index("XGBoost Regressor") if "XGBoost Regressor" in regressor_choices() else 0), help="Predicts the actual VI net-add growth percentage for the selected future month.")
        st.caption("Selection target: MAE in percentage points. Lower is better.")

    st.markdown("<div class='note'><b>Important:</b> choosing a name does not change the active model. The app trains the selected algorithm pair separately for M+1, M+2 and M+3 only after you click <b>Train and deploy selected models</b>.</div>", unsafe_allow_html=True)

    b1, b2 = st.columns([1, 1])
    with b1:
        compare_clicked = st.button("Compare algorithms (M+1 validation)", use_container_width=True)
    with b2:
        train_clicked = st.button("Train and deploy for M+1, M+2 and M+3", type="primary", use_container_width=True)

    if compare_clicked:
        with st.spinner("Training candidate algorithms on the training period and comparing validation performance..."):
            try:
                class_table, reg_table, split_info = model_comparison(df, bundle["features"])
                st.session_state["model_compare_class"] = class_table
                st.session_state["model_compare_reg"] = reg_table
                st.session_state["model_compare_split"] = split_info
                st.success("Algorithm comparison completed. Validation data was used for model comparison.")
            except Exception as exc:
                st.error(f"Model comparison failed: {exc}")

    if "model_compare_class" in st.session_state:
        st.subheader("Classification comparison • Validation")
        class_table = st.session_state["model_compare_class"]
        st.dataframe(class_table.style.format({c: "{:.3f}" for c in class_table.select_dtypes(include=[np.number]).columns}), use_container_width=True, hide_index=True)
        st.caption("Best direction: higher F1, with precision and recall reviewed together. Accuracy alone can hide missed decline cases.")
        st.subheader("Regression comparison • Validation")
        reg_table = st.session_state["model_compare_reg"]
        st.dataframe(reg_table.style.format({c: "{:.3f}" for c in reg_table.select_dtypes(include=[np.number]).columns}), use_container_width=True, hide_index=True)
        st.caption("Best direction: lower MAE and RMSE. R² closer to 1 is better; a negative R² means worse than predicting the average.")
        split_info = st.session_state["model_compare_split"]
        st.caption(f"Chronological split: {len(split_info['train_months'])} training months, {len(split_info['validation_months'])} validation months, {len(split_info['test_months'])} final test months. One-month purge gaps are used at the boundaries.")

    if train_clicked:
        with st.spinner(f"Training {class_name} and {reg_name}, evaluating them, then refreshing the production models..."):
            try:
                new_bundle, details = train_deploy_selected(df, bundle, class_name, reg_name)
                horizon_models = {}
                horizon_details = {}
                for horizon in (2, 3):
                    trained_horizon, horizon_info = train_direct_horizon(
                        df, list(bundle["features"]), horizon, class_name, reg_name
                    )
                    horizon_models[str(horizon)] = trained_horizon
                    horizon_details[str(horizon)] = horizon_info
                new_bundle["horizon_models"] = horizon_models
                new_bundle["source_data_end"] = pd.Timestamp(df["report_month"].max()).isoformat()
                write_bundle_atomically(new_bundle)
                st.session_state["last_training_details"] = details
                st.session_state["last_horizon_training_details"] = horizon_details
                st.session_state["last_deployed_models"] = (class_name, reg_name)
                st.success("Selected algorithms trained and saved separately for M+1, M+2 and M+3. The forecast selector is now available for all three horizons.")
                st.rerun()
            except Exception as exc:
                st.error(f"Training/deployment did not complete. The previous model bundle remains active. Details: {exc}")

    if "last_training_details" in st.session_state:
        details = st.session_state["last_training_details"]
        st.subheader("Latest training run results")
        st.write(f"Active pair: **{st.session_state.get('last_deployed_models', ('',''))[0]} + {st.session_state.get('last_deployed_models', ('',''))[1]}**")
        st.markdown("**Validation results** — used to assess/select models")
        vc, vr = st.columns(2)
        with vc:
            st.dataframe(pd.DataFrame([details["validation_classification"]], index=["Classification"]).style.format("{:.3f}"), use_container_width=True)
            st.caption("Higher F1 is better. Recall measures how many actual decline cases were found.")
        with vr:
            st.dataframe(pd.DataFrame([details["validation_regression"]], index=["Regression"]).style.format("{:.3f}"), use_container_width=True)
            st.caption("Lower MAE/RMSE is better. MAE is the average absolute error in percentage points.")
        st.markdown("**Final holdout test results** — later period, not used to fit the test models")
        tc, tr = st.columns(2)
        with tc:
            st.dataframe(pd.DataFrame([details["test_classification"]], index=["Classification"]).style.format("{:.3f}"), use_container_width=True)
            st.write("Confusion matrix (actual rows × predicted columns; order 0, 1):")
            st.dataframe(pd.DataFrame(details["confusion_matrix"], index=["Actual 0", "Actual 1"], columns=["Predicted 0", "Predicted 1"]), use_container_width=True)
        with tr:
            st.dataframe(pd.DataFrame([details["test_regression"]], index=["Regression"]).style.format("{:.3f}"), use_container_width=True)
        st.caption(f"Production M+1 model refit on all {details['training_rows']:,} labelled observations across {details['training_months']} labelled months. Test period: {month_label(details['test_start'])} – {month_label(details['test_end'])}.")
        saved_horizons = bundle.get("horizon_models", {})
        if saved_horizons:
            st.subheader("Direct multi-horizon model results")
            rows = []
            for h in sorted(saved_horizons, key=int):
                hb = saved_horizons[h]
                vm = hb.get("validation_metrics", {})
                tm = hb.get("test_metrics", {})
                vc = vm.get("classification", {})
                vr = vm.get("regression", {})
                tc = tm.get("classification", {})
                tr = tm.get("regression", {})
                rows.append({
                    "Horizon": f"M+{h}",
                    "Forecast from latest input": month_label(latest_month + pd.DateOffset(months=int(h))),
                    "Validation F1": vc.get("F1", np.nan),
                    "Validation Recall": vc.get("Recall", np.nan),
                    "Validation MAE (pp)": vr.get("MAE (pp)", np.nan),
                    "Test F1": tc.get("F1", np.nan),
                    "Test Recall": tc.get("Recall", np.nan),
                    "Test MAE (pp)": tr.get("MAE (pp)", np.nan),
                    "Test rows": hb.get("test_rows", np.nan),
                })
            htable = pd.DataFrame(rows)
            st.dataframe(htable.style.format({c: "{:.3f}" for c in htable.select_dtypes(include=[np.number]).columns}), use_container_width=True, hide_index=True)
            st.caption("M+2 and M+3 are separate direct-horizon models, not shifted M+1 predictions. F1/recall assess decline alerts; lower MAE is better. Longer horizons may be less reliable.")

    if "last_training_details" not in st.session_state and bundle.get("validation_metrics"):
        st.subheader("Saved M+1 model evaluation")
        sm1v = bundle.get("validation_metrics", {})
        sm1t = bundle.get("test_metrics", {})
        s1, s2 = st.columns(2)
        with s1:
            st.write("**Validation metrics**")
            st.dataframe(pd.DataFrame([
                {"Task": "Classification", **sm1v.get("classification", {})},
                {"Task": "Regression", **sm1v.get("regression", {})},
            ]).set_index("Task").style.format("{:.3f}"), use_container_width=True)
        with s2:
            st.write("**Held-out test metrics**")
            st.dataframe(pd.DataFrame([
                {"Task": "Classification", **sm1t.get("classification", {})},
                {"Task": "Regression", **sm1t.get("regression", {})},
            ]).set_index("Task").style.format("{:.3f}"), use_container_width=True)
        st.caption("Classification: higher F1/recall is generally preferred. Regression: lower MAE/RMSE is preferred.")
    if "last_training_details" not in st.session_state and bundle.get("horizon_models"):
        st.subheader("Saved direct-horizon evaluation")
        saved_rows=[]
        for h, hb in sorted(bundle["horizon_models"].items(), key=lambda kv:int(kv[0])):
            vm=hb.get("validation_metrics", {}); tm=hb.get("test_metrics", {})
            vc=vm.get("classification", {}); vr=vm.get("regression", {})
            tc=tm.get("classification", {}); tr=tm.get("regression", {})
            saved_rows.append({
                "Horizon": f"M+{h}",
                "Validation F1": vc.get("F1", np.nan),
                "Validation Recall": vc.get("Recall", np.nan),
                "Validation MAE (pp)": vr.get("MAE (pp)", np.nan),
                "Test F1": tc.get("F1", np.nan),
                "Test Recall": tc.get("Recall", np.nan),
                "Test MAE (pp)": tr.get("MAE (pp)", np.nan),
                "Test rows": hb.get("test_rows", np.nan),
            })
        st.dataframe(pd.DataFrame(saved_rows).style.format({c:"{:.3f}" for c in pd.DataFrame(saved_rows).select_dtypes(include=[np.number]).columns}), use_container_width=True, hide_index=True)
        st.caption("M+2/M+3 are separately trained direct forecasts. Current test recall is modest, so treat their decline alerts cautiously.")

    with st.expander("What do the evaluation values mean?"):
        st.markdown(
            "**Classification:** Accuracy = overall correct predictions; Precision = how many alerts were correct; "
            "Recall = how many actual decline cases were found; F1 balances precision and recall. Higher is better, "
            "but recall is especially important when missing a decline is costly.\n\n"
            "**Regression:** MAE = average absolute prediction error in percentage points; lower is better. "
            "RMSE penalises larger errors more heavily; lower is better. R² describes explained variation; closer to 1 is better."
        )
    st.warning("After each new month is appended, revisit this page and explicitly retrain. Uploading a PDF alone does not retrain the algorithms.")

# -----------------------------------------------------------------------------
# Page 4: Update data from TRAI report
# -----------------------------------------------------------------------------
elif page == "Update Data":
    st.title("Update data from TRAI reports")
    st.caption("Upload delayed monthly reports together. The app processes them in reporting-month order and only appends consecutive, validated months.")
    st.markdown(
        f"<div class='panel'><b>Current workbook ends:</b> {month_label(latest_month)}<br>"
        f"<b>Next accepted report month:</b> {month_label(forecast_month)}<br>"
        "<span class='muted'>You may upload more than one PDF. Older months are cross-checked; missing months must be supplied before later months.</span></div>",
        unsafe_allow_html=True,
    )
    uploaded_files = st.file_uploader(
        "Upload one or more TRAI monthly PDFs (for example, August and September)",
        type=["pdf"], accept_multiple_files=True, key="new_trai_pdfs",
    )
    if uploaded_files:
        parsed_items = []
        try:
            with st.spinner("Reading TRAI tables and checking report months..."):
                for uploaded in uploaded_files:
                    parsed = extract_trai_pdf(uploaded.getvalue())
                    parsed_items.append({"name": uploaded.name, "parsed": parsed})
            parsed_items.sort(key=lambda item: pd.Timestamp(item["parsed"]["report_month"]))
            parsed_reports = [item["parsed"] for item in parsed_items]
            stage = stage_trai_report_sequence(df, parsed_reports, list(bundle["features"]))

            st.success(f"Read {len(parsed_items)} report(s). Reports were sorted chronologically and checked against the workbook.")
            report_rows = []
            for item, status in zip(parsed_items, stage["statuses"]):
                p = item["parsed"]
                checks = status["checks"]
                report_rows.append({
                    "PDF file": item["name"],
                    "Reporting month": month_label(p["report_month"]),
                    "Previous month": month_label(p["previous_month"]),
                    "Published": str(p.get("publication_date") or "Not read"),
                    "Circles": p["audit"]["unique_circles"],
                    "Continuity checks": f"{checks['matched_fields']}/{checks['total_checks']}",
                    "Status": status["status"],
                })
            st.dataframe(pd.DataFrame(report_rows), use_container_width=True, hide_index=True)

            if not stage["new_rows"].empty:
                new_months = sorted(pd.to_datetime(stage["new_rows"]["report_month"]).dt.to_period("M").unique())
                st.markdown(
                    f"<div class='success-note'><b>Ready to append:</b> {len(new_months)} month(s), "
                    f"{len(stage['new_rows'])} circle-month rows ({', '.join(str(m) for m in new_months)}). "
                    "Each report's previous-month subscriber totals and MNP values reconcile to the preceding history.</div>",
                    unsafe_allow_html=True,
                )
                if st.button(f"Validate and append {len(new_months)} month(s) to workbook", type="primary"):
                    try:
                        updated_count, backup_path = save_updated_workbook_batch(df, stage["new_rows"])
                        st.success(
                            f"Added {len(new_months)} month(s) / {len(stage['new_rows'])} rows. "
                            f"Workbook now contains {updated_count:,} rows. Backup: {backup_path.name}."
                        )
                        st.info(
                            f"Data now runs through {month_label(max(pd.to_datetime(stage['new_rows']['report_month'])))}. "
                            "The saved M+1 model can forecast the following month. Train the direct M+2/M+3 models separately from Model Selection & Evaluation before using longer horizons."
                        )
                        st.cache_data.clear()
                        load_model_bundle.clear()
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Update cancelled. The workbook was not changed. Details: {exc}")
            else:
                st.info("All uploaded report months already exist in the workbook and passed cross-checks. Nothing needs to be appended.")
        except TRAIExtractionError as exc:
            st.error(f"TRAI extraction stopped safely: {exc}")
        except Exception as exc:
            st.error(f"The reports were read but a validation step failed: {exc}")

    st.divider()
    st.subheader("Recommended monthly workflow")
    st.markdown(
        "1. Upload the latest available TRAI PDF reports together, even when reports arrive late.\n"
        "2. The app sorts them by reporting month and checks all 22 circles and month-to-month continuity.\n"
        "3. Append only after every continuity check passes; the newest month's M+1 target remains blank.\n"
        "4. Go to Model Selection & Evaluation and retrain/deploy the algorithms you want to use.\n"
        "5. Review the updated overview and circle predictions."
    )
    st.warning("Uploading multiple months is supported, but every missing month must be included. The app never fills missing subscriber history with estimates.")
