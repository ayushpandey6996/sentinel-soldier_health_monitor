
import json
import math
import random
import time
from datetime import datetime, timezone

import paho.mqtt.client as mqtt

from predict_activity import ActivityPredictor
BROKER = "broker.hivemq.com"
PORT = 1883
TOPIC = "soldier/watch/health/ayush-demo-7f3a"

SAMPLE_RATE = 100
VITALS_INTERVAL = 1.0
PREDICTION_INTERVAL = 2.0

print("Loading LSTM model...")
predictor = ActivityPredictor()
print("LSTM model loaded.")

client = mqtt.Client(
    callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
    client_id="simulated-soldier-watch",
)

print("Connecting to MQTT...")
client.connect(BROKER, PORT, 60)
client.loop_start()


def make_ecg_sample(sample_index, heart_rate):
    """Generate an artificial ECG-like sample, not a clinical ECG."""
    beat_period = 60.0 / max(heart_rate, 1)
    phase = ((sample_index / SAMPLE_RATE) % beat_period) / beat_period

    p = 0.12 * math.exp(-((phase - 0.18) / 0.035) ** 2)
    q = -0.12 * math.exp(-((phase - 0.38) / 0.012) ** 2)
    r = 1.00 * math.exp(-((phase - 0.40) / 0.009) ** 2)
    s = -0.25 * math.exp(-((phase - 0.42) / 0.014) ** 2)
    t = 0.30 * math.exp(-((phase - 0.68) / 0.07) ** 2)
    noise = random.uniform(-0.015, 0.015)

    return round(p + q + r + s + t + noise, 4)


sample_index = 0
last_vitals_time = 0.0
last_prediction_time = 0.0

heart_rate = 80
pulse_rate = 80
spo2 = 98.0
temperature = 36.8
movement = "Waiting for prediction"
confidence = 0.0

try:
    while True:
        now = time.monotonic()

        if now - last_vitals_time >= VITALS_INTERVAL:
            heart_rate = random.randint(65, 110)
            pulse_rate = max(
                40, heart_rate + random.randint(-2, 2)
            )
            spo2 = round(random.uniform(95.0, 99.0), 1)
            temperature = round(random.uniform(36.3, 37.5), 1)
            last_vitals_time = now

        if now - last_prediction_time >= PREDICTION_INTERVAL:
            try:
                result = predictor.predict_next()
                movement = result["movement"]
                confidence = result["confidence"]

                print(
                    f"LSTM: {movement} "
                    f"(confidence {confidence:.1%})"
                )
            except Exception as error:
                print("Prediction error:", error)

            last_prediction_time = now

        data = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "heart_rate_bpm": heart_rate,
            "pulse_rate_bpm": pulse_rate,
            "spo2_percent": spo2,
            "body_temperature_c": temperature,
            "ecg_mv": make_ecg_sample(sample_index, heart_rate),
            "movement": movement,
            "movement_confidence": round(confidence, 4),
            "source": "simulated",
            "movement_source": "UCI HAR + LSTM",
        }

        client.publish(TOPIC, json.dumps(data), qos=0)

        sample_index += 1
        time.sleep(1.0 / SAMPLE_RATE)

except KeyboardInterrupt:
    print("\nStopping simulator.")

finally:
    client.loop_stop()
    client.disconnect()
    print("Disconnected from MQTT.")
