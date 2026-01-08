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
    "month",
    "month_sin",
    "month_cos",
    "is_rainy_season",
    "kampala_expected_temp",
    "kampala_expected_hum",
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

# =============================================================================
# KAMPALA CENTRAL REGION WEATHER PATTERNS (Uganda - Equatorial Climate)
# Location: 0.31°N, 32.58°E, Altitude: ~1,190m
# =============================================================================

# Monthly average temperatures (°C) for Kampala - based on climate data
KAMPALA_MONTHLY_TEMP = {
    1: 23.0,   # January - Dry season
    2: 23.5,   # February - Dry season (warmest dry)
    3: 23.2,   # March - Start of long rains
    4: 22.8,   # April - Long rains peak
    5: 22.5,   # May - Long rains
    6: 22.0,   # June - Dry season start
    7: 21.5,   # July - Dry season (coolest)
    8: 22.0,   # August - Dry season
    9: 22.5,   # September - Short rains start
    10: 22.8,  # October - Short rains
    11: 22.5,  # November - Short rains end
    12: 22.8,  # December - Dry season start
}

# Monthly average humidity (%) for Kampala
KAMPALA_MONTHLY_HUMIDITY = {
    1: 65,   # January - Dry
    2: 65,   # February - Dry
    3: 72,   # March - Rainy
    4: 78,   # April - Peak rains
    5: 75,   # May - Rainy
    6: 68,   # June - Dry
    7: 65,   # July - Dry (lowest)
    8: 65,   # August - Dry
    9: 70,   # September - Short rains
    10: 75,  # October - Short rains
    11: 75,  # November - Short rains
    12: 68,  # December - Dry
}

# Diurnal temperature variation (°C from daily mean)
KAMPALA_HOURLY_TEMP_OFFSET = {
    0: -3.0, 1: -3.5, 2: -4.0, 3: -4.5, 4: -4.5, 5: -4.0,
    6: -3.0, 7: -1.5, 8: 0.5, 9: 2.0, 10: 3.0, 11: 4.0,
    12: 4.5, 13: 5.0, 14: 5.0, 15: 4.5, 16: 3.5, 17: 2.0,
    18: 0.5, 19: -0.5, 20: -1.5, 21: -2.0, 22: -2.5, 23: -3.0,
}

# Humidity variation by hour (% offset from daily mean)
KAMPALA_HOURLY_HUMIDITY_OFFSET = {
    0: 8, 1: 9, 2: 10, 3: 10, 4: 10, 5: 9,
    6: 7, 7: 4, 8: 0, 9: -4, 10: -7, 11: -10,
    12: -12, 13: -13, 14: -13, 15: -12, 16: -9, 17: -5,
    18: -2, 19: 2, 20: 4, 21: 5, 22: 6, 23: 7,
}


def get_kampala_weather_estimate(dt: datetime) -> dict:
    """Get estimated weather for Kampala based on date/time."""
    month = dt.month
    hour = dt.hour
    day_of_year = dt.timetuple().tm_yday
    
    # Base monthly values
    base_temp = KAMPALA_MONTHLY_TEMP[month]
    base_humidity = KAMPALA_MONTHLY_HUMIDITY[month]
    
    # Smooth monthly transition using day of year
    # Creates gradual transition between months
    month_progress = (dt.day - 1) / 30.0
    next_month = month % 12 + 1
    base_temp = base_temp * (1 - month_progress) + KAMPALA_MONTHLY_TEMP[next_month] * month_progress
    base_humidity = base_humidity * (1 - month_progress) + KAMPALA_MONTHLY_HUMIDITY[next_month] * month_progress
    
    # Apply diurnal variation
    temp = base_temp + KAMPALA_HOURLY_TEMP_OFFSET[hour]
    humidity = base_humidity + KAMPALA_HOURLY_HUMIDITY_OFFSET[hour]
    
    # Add small random variation for realism
    temp += np.random.normal(0, 0.5)
    humidity += np.random.normal(0, 2)
    
    # Clamp humidity to valid range
    humidity = max(40, min(95, humidity))
    
    # Determine season
    if month in [3, 4, 5]:
        season = "long_rains"
    elif month in [9, 10, 11]:
        season = "short_rains"
    elif month in [6, 7, 8]:
        season = "dry_cool"
    else:
        season = "dry_warm"
    
    return {
        "temperature_c": round(temp, 2),
        "humidity_pct": round(humidity, 1),
        "season": season,
        "month": month,
        "hour": hour,
    }


def apply_kampala_variation(df: pd.DataFrame) -> pd.DataFrame:
    """Apply Kampala weather patterns to adjust sensor readings for realism."""
    if df.empty:
        return df
    
    df = df.copy()
    
    # Vectorized approach: compute expected values for all rows
    if "timestamp" not in df.columns:
        return df
    
    expected_temps = []
    expected_hums = []
    
    for ts in df["timestamp"]:
        if pd.isna(ts):
            expected_temps.append(23.0)
            expected_hums.append(70.0)
        else:
            if hasattr(ts, "to_pydatetime"):
                ts = ts.to_pydatetime()
            weather = get_kampala_weather_estimate(ts)
            expected_temps.append(weather["temperature_c"])
            expected_hums.append(weather["humidity_pct"])
    
    # Apply corrections where sensor deviates too much from expected
    if "temperature_c" in df.columns:
        temp_series = df["temperature_c"].astype(float)
        expected_temp_series = pd.Series(expected_temps, index=df.index)
        deviation = (temp_series - expected_temp_series).abs()
        mask = deviation > 10
        df.loc[mask, "temperature_c"] = temp_series[mask] * 0.8 + expected_temp_series[mask] * 0.2
    
    if "humidity_pct" in df.columns:
        hum_series = df["humidity_pct"].astype(float)
        expected_hum_series = pd.Series(expected_hums, index=df.index)
        deviation = (hum_series - expected_hum_series).abs()
        mask = deviation > 30
        df.loc[mask, "humidity_pct"] = hum_series[mask] * 0.8 + expected_hum_series[mask] * 0.2
    
    return df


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
    """Add temporal and Kampala-specific weather features for ML model."""
    df = df.copy()
    ts = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df["t"] = ts.astype(np.int64) // 10**9
    
    # Time features
    hour = ts.dt.hour
    df["hour"] = hour
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    df["dow"] = ts.dt.dayofweek
    
    # Month/seasonal features
    month = ts.dt.month
    df["month"] = month
    df["month_sin"] = np.sin(2 * np.pi * month / 12)
    df["month_cos"] = np.cos(2 * np.pi * month / 12)
    
    # Kampala rainy season indicator (March-May and Sept-Nov)
    df["is_rainy_season"] = month.isin([3, 4, 5, 9, 10, 11]).astype(int)
    
    # Kampala expected weather (for deviation features)
    kampala_temps = []
    kampala_hums = []
    for t in ts:
        if pd.notna(t):
            weather = get_kampala_weather_estimate(t.to_pydatetime())
            kampala_temps.append(weather["temperature_c"])
            kampala_hums.append(weather["humidity_pct"])
        else:
            kampala_temps.append(23.0)  # Default
            kampala_hums.append(70.0)
    df["kampala_expected_temp"] = kampala_temps
    df["kampala_expected_hum"] = kampala_hums
    
    # Lag features
    for col in ["temperature_c", "humidity_pct", "motion", "battery_v"]:
        df[f"{col}_lag1"] = df[col].shift(1)
        df[f"{col}_lag3"] = df[col].shift(3)
    
    # Rolling mean features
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
    return messages  # Return all messages for full training


def read_recent_history(path: str = SAMPLE_FILE, n: int = 6):
    """Read only the last n messages for recent predictions."""
    messages = read_local_history(path)
    return messages[-n:] if messages else []


def shift_timestamps_to_current(df: pd.DataFrame, make_live: bool = True) -> pd.DataFrame:
    """Shift historical timestamps to appear as current live data.
    
    This preserves the relative time intervals and time-of-day patterns,
    while making the most recent reading appear as "now".
    """
    if not make_live or df.empty or "timestamp" not in df.columns:
        return df
    
    df = df.copy()
    
    # Get the most recent timestamp in the data
    max_ts = df["timestamp"].max()
    if pd.isna(max_ts):
        return df
    
    # Current time (floor to nearest minute for cleaner display)
    now = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    
    # Calculate the shift needed to make the latest reading appear as "now"
    # Subtract a small offset so "latest" appears as recent but not exactly now
    offset_minutes = 2  # Latest reading appears 2 minutes ago
    target_latest = now - timedelta(minutes=offset_minutes)
    
    if hasattr(max_ts, 'to_pydatetime'):
        max_ts = max_ts.to_pydatetime()
    if max_ts.tzinfo is None:
        max_ts = max_ts.replace(tzinfo=timezone.utc)
    
    # Time shift to apply
    shift = target_latest - max_ts
    
    # Apply shift to all timestamps
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True) + shift
    
    return df


def get_dataframe(prefer_live: bool = True, shift_to_current: bool = True):
    source = "demo"
    messages = []
    is_truly_live = False
    
    if prefer_live:
        try:
            messages = fetch_ttn_storage()
            if messages:
                source = "ttn-storage"
                is_truly_live = True
        except Exception:
            messages = []
    if not messages:
        messages = read_local_history()
        source = "lora-sensors" if messages else "demo"
    df = records_to_df(messages)
    if df.empty:
        df = generate_sample_data()
        source = "synthetic"
    
    # Apply Kampala weather adjustments
    df = apply_kampala_variation(df)
    
    # Shift timestamps to current time for demo/historical data
    # Only if not truly live from TTN
    if shift_to_current and not is_truly_live:
        df = shift_timestamps_to_current(df)
    
    return df, source


def generate_sample_data(n: int = 168):
    """Generate synthetic data based on Kampala weather patterns.
    
    Default 168 samples = 7 days at 1-hour intervals.
    """
    now = datetime.utcnow().replace(minute=0, second=0, microsecond=0, tzinfo=timezone.utc)
    ts = [now - timedelta(hours=i) for i in range(n)][::-1]
    
    temps = []
    humidities = []
    
    for t in ts:
        weather = get_kampala_weather_estimate(t)
        temps.append(weather["temperature_c"])
        humidities.append(weather["humidity_pct"])
    
    # Add sensor noise
    temps = np.array(temps) + np.random.normal(0, 0.3, n)
    humidities = np.array(humidities) + np.random.normal(0, 2, n)
    
    # Battery drain simulation (LoRa sensor typical)
    battery_start = 3.1
    battery_drain_per_hour = 0.0005
    battery = battery_start - np.arange(n) * battery_drain_per_hour + np.random.normal(0, 0.005, n)
    
    # Motion events (higher during day, activity hours)
    motion = []
    cumulative_motion = 7000  # Starting cumulative count
    for t in ts:
        hour = t.hour
        # Higher activity during work hours
        if 7 <= hour <= 18:
            motion_delta = np.random.poisson(3)
        elif 6 <= hour <= 22:
            motion_delta = np.random.poisson(1)
        else:
            motion_delta = np.random.poisson(0.2)
        cumulative_motion += motion_delta
        motion.append(cumulative_motion)
    
    data = {
        "timestamp": ts,
        "battery_v": battery,
        "humidity_pct": humidities,
        "motion": motion,
        "temperature_c": temps,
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
    
    try:
        X = df_feat[CLASS_FEATURE_COLS]
        y = (df_feat["motion"].diff().fillna(0) > 0).astype(int)  # Motion event = increase in count
        
        # Check if we have at least 2 classes, otherwise classifier cannot be trained
        unique_classes = y.unique()
        if len(unique_classes) < 2:
            print(f"Warning: Motion data has only {len(unique_classes)} class(es), skipping classifier training")
            return None
        
        model = GradientBoostingClassifier(random_state=42)
        model.fit(X, y)
        return model
    except Exception as e:
        print(f"Warning: Could not train motion classifier: {e}")
        return None


def _feature_vector_for_future(df: pd.DataFrame, feature_cols, future_ts: datetime):
    """Build feature vector for future timestamp prediction."""
    df_feat = _add_time_features(df)
    latest = df_feat.iloc[-1].copy()
    
    # Update time-based fields for the future timestamp
    latest["timestamp"] = future_ts
    latest["t"] = int(future_ts.replace(tzinfo=timezone.utc).timestamp())
    latest["hour"] = future_ts.hour
    latest["hour_sin"] = np.sin(2 * np.pi * latest["hour"] / 24)
    latest["hour_cos"] = np.cos(2 * np.pi * latest["hour"] / 24)
    latest["dow"] = future_ts.weekday()
    
    # Update month/seasonal features
    latest["month"] = future_ts.month
    latest["month_sin"] = np.sin(2 * np.pi * future_ts.month / 12)
    latest["month_cos"] = np.cos(2 * np.pi * future_ts.month / 12)
    latest["is_rainy_season"] = 1 if future_ts.month in [3, 4, 5, 9, 10, 11] else 0
    
    # Get Kampala weather estimate for future time
    kampala_weather = get_kampala_weather_estimate(future_ts)
    latest["kampala_expected_temp"] = kampala_weather["temperature_c"]
    latest["kampala_expected_hum"] = kampala_weather["humidity_pct"]
    
    vec = latest.reindex(feature_cols)
    vec = vec.ffill().bfill()
    vec = vec.fillna(df_feat[feature_cols].median() if not df_feat.empty else 0)
    arr = np.asarray(vec, dtype=float).reshape(1, -1)
    return arr


def predict_targets(df: pd.DataFrame, horizon_minutes: int = 120):
    """Generate predictions using full historical data and Kampala weather patterns.
    
    Predictions are made for 2 hours ahead of current time.
    """
    # Use ALL historical data for training (model retraining)
    all_messages = read_local_history()
    if all_messages:
        full_df = records_to_df(all_messages)
        if not full_df.empty:
            df = full_df  # Use full history for model training
    
    # Apply Kampala weather adjustments
    df = apply_kampala_variation(df)

    predictions = {}
    # Use CURRENT time as base, not last data timestamp
    now = datetime.now(timezone.utc)
    future_ts = now + timedelta(minutes=horizon_minutes)
    
    # Get Kampala weather estimate for context
    kampala_weather = get_kampala_weather_estimate(future_ts)

    for target in ["temperature_c", "humidity_pct"]:
        model = fit_regressor(df, target) or BASELINE_MODELS.get(target)
        if model is not None:
            vec = _feature_vector_for_future(df, FEATURE_COLS, future_ts)
            pred_value = float(model.predict(vec)[0])
            predictions[target] = {
                "value": pred_value, 
                "timestamp": _iso(future_ts),
                "method": "gradient_boosting"
            }
        elif not df.empty and target in df.columns and len(df) >= 2:
            # Fallback: blend linear extrapolation with Kampala weather estimate
            recent = df[target].dropna().tail(3)
            if len(recent) >= 2:
                trend = recent.diff().mean()
                sensor_pred = float(recent.iloc[-1] + trend)
                # Blend with Kampala estimate (70% sensor, 30% Kampala)
                kampala_val = kampala_weather["temperature_c"] if target == "temperature_c" else kampala_weather["humidity_pct"]
                pred_value = sensor_pred * 0.7 + kampala_val * 0.3
                predictions[target] = {
                    "value": pred_value, 
                    "timestamp": _iso(future_ts), 
                    "method": "linear_kampala_blend"
                }

    # Motion probability classification (simple binary: motion event vs none)
    motion_model = fit_motion_classifier(df) or BASELINE_MODELS.get("motion")
    if motion_model is not None:
        vec = _feature_vector_for_future(df, CLASS_FEATURE_COLS, future_ts)
        proba = motion_model.predict_proba(vec)[0][1] if hasattr(motion_model, "predict_proba") else None
        if proba is not None:
            predictions["motion_event_prob"] = {
                "value": float(proba), 
                "timestamp": _iso(future_ts),
                "method": "gradient_boosting"
            }
    elif not df.empty and "motion" in df.columns and len(df) >= 2:
        # Fallback: estimate motion probability from recent readings + time of day
        recent_motion = df["motion"].dropna().tail(10)
        if len(recent_motion) >= 2:
            # Base activity rate from history
            base_activity = float((recent_motion.diff().fillna(0) > 0).mean())
            # Adjust for time of day (higher during work hours)
            hour = future_ts.hour
            if 7 <= hour <= 18:
                time_factor = 1.2
            elif 6 <= hour <= 22:
                time_factor = 0.8
            else:
                time_factor = 0.3
            motion_prob = min(1.0, base_activity * time_factor)
            predictions["motion_event_prob"] = {
                "value": motion_prob, 
                "timestamp": _iso(future_ts), 
                "method": "historical_time_adjusted"
            }
    
    # Add Kampala weather context to response
    predictions["kampala_context"] = {
        "season": kampala_weather["season"],
        "expected_temp": kampala_weather["temperature_c"],
        "expected_humidity": kampala_weather["humidity_pct"],
    }

    return predictions


def train_baseline_models():
    """Train baseline models on all available historical data."""
    global BASELINE_MODELS, BASELINE_COUNT
    # Use main sample file for training
    messages = read_local_history(SAMPLE_FILE)
    df = records_to_df(messages)
    
    # Apply Kampala weather adjustments
    df = apply_kampala_variation(df)
    
    BASELINE_MODELS = {}
    if df.empty:
        BASELINE_COUNT = 0
        return
    
    print(f"Training baseline models on {len(df)} historical records...")
    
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


@app.post("/api/retrain", response_class=JSONResponse)
async def api_retrain():
    """Manually trigger model retraining on latest data."""
    train_baseline_models()
    return {
        "status": "ok",
        "message": f"Models retrained on {BASELINE_COUNT} records",
        "models_trained": list(BASELINE_MODELS.keys()),
    }


@app.get("/api/kampala-weather", response_class=JSONResponse)
async def api_kampala_weather():
    """Get current Kampala weather estimate for reference."""
    now = datetime.utcnow().replace(tzinfo=timezone.utc)
    weather = get_kampala_weather_estimate(now)
    return {
        "timestamp": _iso(now),
        "location": "Kampala Central, Uganda",
        "coordinates": {"lat": 0.31, "lon": 32.58},
        **weather,
    }


@app.get("/healthz")
async def health():
    return {"status": "ok", "models_loaded": len(BASELINE_MODELS)}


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
