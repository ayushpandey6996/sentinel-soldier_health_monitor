
import json
import time
import paho.mqtt.client as mqtt

BROKER = "broker.hivemq.com"
PORT = 1883
TOPIC = "soldier/watch/health/ayush-demo-7f3a"

SCENARIOS = [
    ("Normal demo", 75, 98, 36.7, 120, 80, False),
    ("High heart-rate demo", 110, 97, 36.8, 125, 82, False),
    ("High temperature demo", 82, 98, 38.0, 122, 81, False),
    ("Lower SpO2 demo", 88, 92, 37.0, 118, 79, False),
    ("SOS demo", 105, 96, 37.2, 128, 84, True),
]


def main():
    client = mqtt.Client(
        callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
        client_id=f"scenario-tester-{int(time.time())}",
    )

    client.connect(BROKER, PORT, keepalive=30)
    client.loop_start()

    try:
        deadline = time.time() + 10

        while not client.is_connected() and time.time() < deadline:
            time.sleep(0.1)

        if not client.is_connected():
            raise RuntimeError("Could not connect to MQTT broker.")

        for name, hr, spo2, temp, sbp, dbp, sos in SCENARIOS:
            payload = {
                "device_id": "soldier-test",
                "source": "SIMULATED_TEST_SCRIPT",
                "heart_rate_bpm": hr,
                "pulse_rate_bpm": hr,
                "spo2_percent": spo2,
                "body_temperature_c": temp,
                "systolic_bp_mmhg": sbp,
                "diastolic_bp_mmhg": dbp,
                "bp_source": "SIMULATED",
                "temperature_source": "SIMULATED",
                "ecg_mv": 0.0,
                "mpu6050_temperature_c": 27.0,
                "mpu6050_available": False,
                "ax": 0.0,
                "ay": 0.0,
                "az": 1.0,
                "gx": 0.0,
                "gy": 0.0,
                "gz": 0.0,
                "movement": "SIMULATED",
                "movement_source": "SIMULATED",
                "gps_valid": True,
                "latitude": 30.3782,
                "longitude": 76.7767,
                "gps_source": "SIMULATED",
                "lora_enabled": False,
                "lora_source": "SIMULATED_ONLY",
                "emergency": sos,
                "alert": "SOS" if sos else "NORMAL",
                "timestamp_ms": int(time.time() * 1000),
            }

            info = client.publish(
                TOPIC, json.dumps(payload), qos=0
            )
            info.wait_for_publish(timeout=5)
            print(f"Published {name}: result={info.rc}")
            time.sleep(3)

    finally:
        client.loop_stop()
        client.disconnect()


if __name__ == "__main__":
    main()
