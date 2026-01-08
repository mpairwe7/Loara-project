import json
import math
import os
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor

load_dotenv()

REGION = os.getenv("TTN_REGION", "eu1.cloud.thethings.network")
APP_ID = os.getenv("TTN_APP_ID", "")
DEVICE_ID = os.getenv("TTN_DEVICE_ID", "")
API_KEY = os.getenv("TTN_API_KEY", "")
LOOKBACK_H = int(os.getenv("TTN_STORAGE_LOOKBACK_H", "24"))
SAMPLE_FILE = os.getenv("TTN_SAMPLE_FILE", "sample_message_history.json")

app = FastAPI(title="EnviroSense TTN Dashboard", version="2.0")
templates = Jinja2Templates(directory="templates")

static_dir = "static"
if not os.path.exists(static_dir):
    os.makedirs(static_dir, exist_ok=True)
app.mount("/static", StaticFiles(directory=static_dir), name="static")

BASELINE_MODELS = {}
BASELINE_COUNT = 0
FEATURE_COLS = [
    "t",
    "hour",
    "hour_sin",
    "hour_cos",
    "dow",
    "temperature_c_lag1",
    "temperature_c_lag3",
    "humidity_pct_lag1",
    "humidity_pct_lag3",
    "temperature_c_roll3",
    "humidity_pct_roll3",
    "motion_lag1",
    "battery_v",
]
CLASS_FEATURE_COLS = FEATURE_COLS


def _safe_get(dct, *keys):
    cur = dct
    for key in keys:
        if isinstance(cur, dict) and key in cur:
            cur = cur[key]
        else:
            return None
    return cur


def _iso(ts: datetime | None):
    if ts is None:
        return None
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def message_to_record(message: dict):
    uplink = _safe_get(message, "result", "uplink_message") or {}
    decoded = uplink.get("decoded_payload") or uplink.get("payload_fields") or {}

    ts_raw = uplink.get("received_at") or message.get("received_at")
    try:
        ts = datetime.fromisoformat(ts_raw.replace("Z", "+00:00")) if ts_raw else None
    except Exception:
        ts = None

    def pick(*options):
        for name in options:
            if name in decoded and decoded[name] is not None:
                return decoded[name]
        return None

    battery = pick("field1", "battery", "battery_voltage", "bat", "bat_v")
    humidity = pick("field3", "humidity", "hum", "rh", "rel_hum")
    motion = pick("field4", "motion", "motion_count", "pir_count")
    temperature = pick("field5", "temperature", "temp", "temperature_c", "temp_c")

    return {
        "timestamp": ts,
        "battery_v": battery,
        "humidity_pct": humidity,
        "motion": motion,
        "temperature_c": temperature,
    }


def records_to_df(messages):
    rows = [message_to_record(m) for m in messages]
    df = pd.DataFrame(rows)
    if df.empty or "timestamp" not in df.columns:
        return df
    df = df.dropna(subset=["timestamp"])
    if df.empty:
        return df
    df = df.sort_values("timestamp").reset_index(drop=True)
    for col in ["battery_v", "humidity_pct", "motion", "temperature_c"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df


def _add_time_features(df: pd.DataFrame):
    df = df.copy()
    ts = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df["t"] = ts.astype(np.int64) // 10**9
    hour = ts.dt.hour
    df["hour"] = hour
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    df["dow"] = ts.dt.dayofweek
    for col in ["temperature_c", "humidity_pct", "motion", "battery_v"]:
        df[f"{col}_lag1"] = df[col].shift(1)
        df[f"{col}_lag3"] = df[col].shift(3)
    df["temperature_c_roll3"] = df["temperature_c"].rolling(window=3, min_periods=1).mean()
    df["humidity_pct_roll3"] = df["humidity_pct"].rolling(window=3, min_periods=1).mean()
    return df


def fetch_ttn_storage(hours: int = LOOKBACK_H):
    if not all([REGION, APP_ID, DEVICE_ID, API_KEY]):
        return []
    url = f"https://{REGION}/api/v3/as/applications/{APP_ID}/devices/{DEVICE_ID}/packages/storage/uplink_message"
    params = {"last": f"{hours}h"}
    headers = {"Authorization": f"Bearer {API_KEY}"}
    resp = requests.get(url, params=params, headers=headers, timeout=15)
    resp.raise_for_status()
    messages = []
    for line in resp.text.strip().splitlines():
        if not line.strip():
            continue
        try:
            msg = json.loads(line)
            messages.append(msg)
        except json.JSONDecodeError:
            continue
    # Store received API data to sample_message_history.json for persistence
    if messages:
        _append_messages_to_file(messages, SAMPLE_FILE)
    return messages


def _append_messages_to_file(messages: list, filepath: str):
    """Append new messages to the sample history file for persistence."""
    existing = set()
    if os.path.exists(filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    existing.add(line)
    with open(filepath, "a", encoding="utf-8") as f:
        for msg in messages:
            msg_str = json.dumps(msg, separators=(",", ":"))
            if msg_str not in existing:
                f.write(msg_str + "\n")


def read_local_history(path: str = SAMPLE_FILE):
    if not os.path.exists(path):
        return []
    messages = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                messages.append(json.loads(line))
            except json.JSONDecodeError:
                try:
                    messages.append(json.loads(line.rstrip(",")))
                except json.JSONDecodeError:
                    continue
    return messages[-3:]  # Return only the last 3 messages for recent projections


def get_dataframe(prefer_live: bool = True):
    source = "demo"
    messages = []
    if prefer_live:
        try:
            messages = fetch_ttn_storage()
            if messages:
                source = "ttn-storage"
        except Exception:
            messages = []
    if not messages:
        messages = read_local_history()
        source = "lora-sensors" if messages else "demo"
    df = records_to_df(messages)
    if df.empty:
        df = generate_sample_data()
        source = "synthetic"
    return df, source


def generate_sample_data(n: int = 48):
    now = datetime.utcnow().replace(minute=0, second=0, microsecond=0, tzinfo=timezone.utc)
    ts = [now - timedelta(minutes=30 * i) for i in range(n)][::-1]
    base_temp = 24 + np.sin(np.linspace(0, 2 * np.pi, n)) * 1.5
    data = {
        "timestamp": ts,
        "battery_v": 3.6 - np.linspace(0, 0.2, n) + np.random.normal(0, 0.01, n),
        "humidity_pct": 55 + np.random.normal(0, 3, n),
        "motion": np.random.poisson(0.3, n),
        "temperature_c": base_temp + np.random.normal(0, 0.3, n),
    }
    return pd.DataFrame(data)


def detect_anomalies(df: pd.DataFrame, col: str, window: int = 6, z_thresh: float = 2.2):
    if df.empty:
        df[col + "_anomaly"] = False
        return df
    series = df[col].astype(float)
    roll_mean = series.rolling(window=window, min_periods=max(3, window // 2)).mean()
    roll_std = series.rolling(window=window, min_periods=max(3, window // 2)).std()
    z = (series - roll_mean) / roll_std.replace(0, np.nan)
    df[col + "_anomaly"] = z.abs() > z_thresh
    return df


def compute_summary(df: pd.DataFrame):
    if df.empty:
        return {}
    latest = df.iloc[-1]
    return {
        "latest": {
            "temperature_c": _to_py(latest.temperature_c),
            "humidity_pct": _to_py(latest.humidity_pct),
            "battery_v": _to_py(latest.battery_v),
            "motion": _to_py(latest.motion),
            "timestamp": _iso(latest.timestamp),
        },
        "count": int(len(df)),
        "range_hours": float((df.timestamp.max() - df.timestamp.min()).total_seconds() / 3600),
    }


def compute_trends(df: pd.DataFrame):
    if df.empty:
        return {}
    df_idx = df.set_index("timestamp").sort_index()
    hourly = df_idx.resample("1h").mean().dropna(how="all").tail(48)
    hourly_reset = hourly.reset_index()
    ts_series = pd.to_datetime(hourly_reset["timestamp"], utc=True, errors="coerce")
    hourly_reset["timestamp"] = [t.strftime("%H:%M") if pd.notna(t) else "" for t in ts_series]
    trend = {
        "hourly": [_to_py_dict(row) for row in hourly_reset.to_dict(orient="records")],
        "min": _to_py_dict(df_idx.min(numeric_only=True).to_dict()),
        "max": _to_py_dict(df_idx.max(numeric_only=True).to_dict()),
    }
    return trend


def _prepare_supervised(df: pd.DataFrame):
    df_feat = _add_time_features(df)
    df_feat = df_feat.dropna(subset=FEATURE_COLS)
    return df_feat


def fit_regressor(df: pd.DataFrame, target: str):
    if df.empty:
        return None
    df_feat = _prepare_supervised(df)
    df_feat = df_feat.dropna(subset=[target])
    if df_feat.shape[0] < 12:
        return None
    X = df_feat[FEATURE_COLS]
    y = df_feat[target]
    model = GradientBoostingRegressor(loss="huber", random_state=42)
    model.fit(X, y)
    return model


def fit_motion_classifier(df: pd.DataFrame):
    if df.empty:
        return None
    df_feat = _prepare_supervised(df)
    df_feat = df_feat.dropna(subset=["motion"])
    if df_feat.shape[0] < 12:
        return None
    X = df_feat[CLASS_FEATURE_COLS]
    y = (df_feat["motion"] > 0).astype(int)
    model = GradientBoostingClassifier(random_state=42)
    model.fit(X, y)
    return model


def _feature_vector_for_future(df: pd.DataFrame, feature_cols, future_ts: datetime):
    df_feat = _add_time_features(df)
    latest = df_feat.iloc[-1].copy()
    # update time-based fields for the future timestamp
    latest["timestamp"] = future_ts
    latest["t"] = int(future_ts.replace(tzinfo=timezone.utc).timestamp())
    latest["hour"] = future_ts.hour
    latest["hour_sin"] = np.sin(2 * np.pi * latest["hour"] / 24)
    latest["hour_cos"] = np.cos(2 * np.pi * latest["hour"] / 24)
    latest["dow"] = future_ts.weekday()
    vec = latest.reindex(feature_cols)
    vec = vec.ffill().bfill()
    vec = vec.fillna(df[feature_cols].median())
    arr = np.asarray(vec, dtype=float).reshape(1, -1)
    return arr


def predict_targets(df: pd.DataFrame, horizon_minutes: int = 60):
    # Use recent data from sample file for projections
    recent_messages = read_local_history()
    if recent_messages:
        recent_df = records_to_df(recent_messages)
        if not recent_df.empty:
            df = recent_df  # Use recent data for predictions

    predictions = {}
    last_ts = df["timestamp"].max() if not df.empty else datetime.utcnow().replace(tzinfo=timezone.utc)
    future_ts = last_ts + timedelta(minutes=horizon_minutes)

    for target in ["temperature_c", "humidity_pct"]:
        model = fit_regressor(df, target) or BASELINE_MODELS.get(target)
        if model is not None:
            vec = _feature_vector_for_future(df, FEATURE_COLS, future_ts)
            pred_value = float(model.predict(vec)[0])
            predictions[target] = {"value": pred_value, "timestamp": _iso(future_ts)}
        elif not df.empty and target in df.columns and len(df) >= 2:
            # Fallback: linear extrapolation from recent readings when insufficient data for ML model
            recent = df[target].dropna().tail(3)
            if len(recent) >= 2:
                # Simple linear trend extrapolation
                trend = recent.diff().mean()
                pred_value = float(recent.iloc[-1] + trend)
                predictions[target] = {"value": pred_value, "timestamp": _iso(future_ts), "method": "linear"}

    # Motion probability classification (simple binary: motion event vs none)
    motion_model = fit_motion_classifier(df) or BASELINE_MODELS.get("motion")
    if motion_model is not None:
        vec = _feature_vector_for_future(df, CLASS_FEATURE_COLS, future_ts)
        proba = motion_model.predict_proba(vec)[0][1] if hasattr(motion_model, "predict_proba") else None
        if proba is not None:
            predictions["motion_event_prob"] = {"value": float(proba), "timestamp": _iso(future_ts)}
    elif not df.empty and "motion" in df.columns and len(df) >= 2:
        # Fallback: estimate motion probability from recent readings
        recent_motion = df["motion"].dropna().tail(3)
        if len(recent_motion) >= 2:
            motion_activity = float((recent_motion > 0).mean())
            predictions["motion_event_prob"] = {"value": motion_activity, "timestamp": _iso(future_ts), "method": "historical"}

    return predictions


def train_baseline_models():
    global BASELINE_MODELS, BASELINE_COUNT
    messages = read_local_history("message_history.json")
    df = records_to_df(messages)
    BASELINE_MODELS = {}
    if df.empty:
        BASELINE_COUNT = 0
        return
    for target in ["temperature_c", "humidity_pct"]:
        model = fit_regressor(df, target)
        if model:
            BASELINE_MODELS[target] = model
    motion_model = fit_motion_classifier(df)
    if motion_model:
        BASELINE_MODELS["motion"] = motion_model
    BASELINE_COUNT = int(len(df))


def _to_py(val):
    if isinstance(val, (np.generic,)):
        return val.item()
    return val


def _to_py_dict(d: dict):
    return {k: _to_py(v) for k, v in d.items()}


@app.on_event("startup")
async def startup_event():
    train_baseline_models()


@app.get("/", response_class=HTMLResponse)
async def root(request: Request):
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "config": {"region": REGION, "app_id": APP_ID, "device_id": DEVICE_ID},
            "lookback": LOOKBACK_H,
        },
    )


@app.get("/api/data", response_class=JSONResponse)
async def api_data():
    df, source = get_dataframe()
    df = detect_anomalies(detect_anomalies(df, "temperature_c"), "humidity_pct")
    records = []
    for row in df.tail(400).itertuples():
        ts_val = getattr(row, "timestamp", None)
        if ts_val is not None and hasattr(ts_val, "to_pydatetime"):
            ts_dt = ts_val.to_pydatetime()
        elif isinstance(ts_val, datetime):
            ts_dt = ts_val
        else:
            ts_dt = None
        records.append(
            {
                "timestamp": _iso(ts_dt),
                "temperature_c": _to_py(_safe_float(getattr(row, "temperature_c", None))),
                "humidity_pct": _to_py(_safe_float(getattr(row, "humidity_pct", None))),
                "battery_v": _to_py(_safe_float(getattr(row, "battery_v", None))),
                "motion": _to_py(_safe_float(getattr(row, "motion", None))),
                "temperature_c_anomaly": bool(getattr(row, "temperature_c_anomaly", False)),
                "humidity_pct_anomaly": bool(getattr(row, "humidity_pct_anomaly", False)),
            }
        )

    summary = compute_summary(df)
    trend = compute_trends(df)

    return {
        "records": records,
        "summary": summary,
        "trend": trend,
        "source": source,
        "model_info": {"baseline_points": int(BASELINE_COUNT)},
    }


@app.get("/api/predictions", response_class=JSONResponse)
async def api_predictions():
    df, _ = get_dataframe()
    preds = predict_targets(df)
    return {"predictions": preds}


@app.get("/api/trends", response_class=JSONResponse)
async def api_trends():
    df, _ = get_dataframe()
    return compute_trends(df)


@app.get("/healthz")
async def health():
    return {"status": "ok"}


def _safe_float(val):
    try:
        f = float(val)
        if math.isnan(f):
            return None
        return f
    except Exception:
        return None


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=7860, reload=True)
