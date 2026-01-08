import os
import json
import time
from datetime import datetime

import paho.mqtt.client as mqtt
from dotenv import load_dotenv

load_dotenv()

BROKER = os.getenv("TTN_REGION", "eu1.cloud.thethings.network")
PORT = int(os.getenv("TTN_MQTT_PORT", "1883"))
USERNAME = os.getenv("TTN_MQTT_USERNAME") or os.getenv("TTN_APP_ID", "")
API_KEY = os.getenv("TTN_API_KEY", "")
DEVICE_ID = os.getenv("TTN_DEVICE_ID", "")
OUTFILE = os.getenv("TTN_MQTT_OUTFILE", "sample_message_history.json")

TOPIC = f"v3/{USERNAME}/devices/{DEVICE_ID}/up"


def on_connect(client, userdata, flags, rc):
    if rc == 0:
        print("Connected to TTN MQTT broker")
        client.subscribe(TOPIC)
    else:
        print(f"Failed to connect (rc={rc}), retrying in 30s…")
        time.sleep(30)


def on_message(client, userdata, msg):
    payload = json.loads(msg.payload.decode())
    payload["_received_at_client"] = datetime.utcnow().isoformat() + "Z"
    with open(OUTFILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(payload))
        f.write("\n")
    print("Saved uplink to", OUTFILE)


def main():
    if not all([BROKER, USERNAME, API_KEY, DEVICE_ID]):
        raise SystemExit("Missing TTN_* environment variables; see .env.example")

    client = mqtt.Client()
    client.username_pw_set(USERNAME, API_KEY)
    client.on_connect = on_connect
    client.on_message = on_message

    client.connect(BROKER, PORT, 60)
    client.loop_forever()


if __name__ == "__main__":
    main()
