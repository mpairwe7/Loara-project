import os
import json
import time
from datetime import datetime, timedelta

import paho.mqtt.client as mqtt
import requests
from dotenv import load_dotenv

load_dotenv()


# Configuration from environment (falls back to .env/.env.example)
broker = os.getenv("TTN_REGION", "eu1.cloud.thethings.network")
port = int(os.getenv("TTN_MQTT_PORT", "1883"))  # Use 1883 for unencrypted, 8883 for TLS
username = os.getenv("TTN_MQTT_USERNAME") or os.getenv("TTN_APP_ID")
password = os.getenv("TTN_API_KEY")  # TTN API key (also used as MQTT password)
device_id = os.getenv("TTN_DEVICE_ID")
app_id = os.getenv("TTN_APP_ID", "")

if username and username.endswith("@ttn") and not app_id:
    # Remove the @ttn suffix for storage API calls
    app_id = username.replace("@ttn", "")

if not all([broker, port, username, password, device_id]):
    raise SystemExit("Missing TTN_* env vars; see .env.example")

#Fetch Historical Data 
def get_historical_sensor_data():
    url = f"https://{broker}/api/v3/as/applications/{app_id}/devices/{device_id}/packages/storage/uplink_message"

    headers = {"Authorization": f"Bearer {password}"}
    params = {
        "last": "12h"  # get messages from last 12 hours. Max 48 hours. Possible values: 12m (12 minutes)
    }
    response = requests.get(url, headers=headers, params=params, timeout=15)
    if response.status_code == 200:
        response_text = response.text
        with open("sample_message_history.json", "a", encoding="utf-8") as f:  # append to sample file for live data
            f.write(response.text.strip() + "\n")
    else:
        print("Error:", response.status_code, response.text)

get_historical_sensor_data()



#listen for instant notifications
topic = f"v3/{username}/devices/{device_id}/up"  # Topic for uplink messages automatically create by TTN for each sensor/device in your app

# Callback: When connected to broker
def on_connect(client, userdata, flags, rc):
    if rc == 0:
        print("Connected to TTN MQTT broker!")
        client.subscribe(topic)  # Subscribe to uplink topic
    else:
        print(f"Failed to connect, return code {rc}")
        print("Reconnect failed, retrying in 5 minutes...")
        time.sleep(5*60)


# Callback: When a message is received
def on_message(client, userdata, msg):
    # print(f"Message received on topic {msg.topic}")
    
    payload["_received_at_client"] = datetime.utcnow().isoformat() + "Z"
    with open("sample_message_history.json", "a", encoding="utf-8") as f:  # append live data
        f.write(json.dumps(payload) + "\n")
    
    # Extract the sensor data from the payload and use it for realtime notifications and building your dashboard
    
          
   
    

# Set up MQTT client
client = mqtt.Client()
client.username_pw_set(username, password)
# client.tls_set()  # Use TLS for secure connection
client.on_connect = on_connect
client.on_message = on_message

# Connect to broker and start loop
client.connect(broker, port, 60)
client.loop_forever()






