
import json
import paho.mqtt.client as mqtt

BROKER = "broker.hivemq.com"
PORT = 1883
TOPIC = "soldier/watch/health/ayush-demo-7f3a"


def on_connect(client, userdata, flags, reason_code, properties):
    print("MQTT connection result:", reason_code)

    if reason_code == 0:
        client.subscribe(TOPIC)
        print("Subscribed to:", TOPIC)


def on_message(client, userdata, message):
    try:
        data = json.loads(message.payload.decode("utf-8"))
        print(json.dumps(data, indent=2))

        motion_keys = ("ax", "ay", "az", "gx", "gy", "gz")
        print(
            "Six motion fields present:",
            all(key in data for key in motion_keys)
        )

    except Exception as exc:
        print("Invalid JSON:", exc)


client = mqtt.Client(
    callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
    client_id="soldier-watch-receiver",
)

client.on_connect = on_connect
client.on_message = on_message

client.connect(BROKER, PORT, keepalive=30)
client.loop_forever()
