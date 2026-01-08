# EnviroSense TTN Dashboard

FastAPI + Plotly-powered dashboard for The Things Network uplinks: live visualization, trend cues, anomaly hints, and quick predictions. Designed for clarity and easy Ops handoff.

## Quick start (local)

```bash
pip install -r requirements.txt
cp .env.example .env  # prefilled with TTN creds from the provided script; adjust if needed
uvicorn app:app --reload --port 7860
```

Open http://localhost:7860 to see the dashboard.

## Environment

`TTN_REGION` (default `eu1.cloud.thethings.network`)
`TTN_APP_ID` (used for storage API)
`TTN_MQTT_USERNAME` (used for MQTT; defaults to `TTN_APP_ID`)
`TTN_DEVICE_ID`
`TTN_API_KEY` (used for both storage API and MQTT password)
`TTN_MQTT_PORT` (default `1883`)
`TTN_MQTT_OUTFILE` (default `live_messages.ndjson`)
`TTN_STORAGE_LOOKBACK_H` (default `24`)

The `.env.example` is pre-populated with the credentials that were hard-coded in `temp_humidity_motion_sensor_data_lora.py` for convenience.

## Docker

```bash
docker build -t ttn-dashboard .
docker run -p 7860:7860 \
  -e TTN_REGION=eu1.cloud.thethings.network \
  -e TTN_APP_ID=bd-test-app2 \
  -e TTN_MQTT_USERNAME=bd-test-app2@ttn \
  -e TTN_DEVICE_ID=lht65n-01-temp-humidity-sensor \
  -e TTN_API_KEY=your-key \
  ttn-dashboard
```

## Notes

- Data comes from TTN Storage Integration when credentials are present; otherwise we fall back to `sample_message_history.json` or synthetic data so the UI always works.
- Linear regression models are trained on your history file at startup and refreshed on each fetch; predictions are exposed at `/api/predictions` and visualized on the dashboard.
- MQTT ingestion remains available via `ingest_mqtt.py` (writes NDJSON to disk for later analysis).
