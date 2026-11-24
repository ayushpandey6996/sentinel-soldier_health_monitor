import json
import time
import queue
import threading
from datetime import datetime

import pandas as pd
import streamlit as st
import paho.mqtt.client as mqtt


# =====================================================
# CONFIGURATION
# =====================================================

BROKER = "broker.hivemq.com"
PORT = 1883

TOPIC = "soldier/watch/health/ayush-demo-7f3a"

MAX_HISTORY = 1000
WINDOW_SIZE = 128


# =====================================================
# STREAMLIT PAGE
# =====================================================

st.set_page_config(
    page_title="Soldier Health Monitoring",
    page_icon="🪖",
    layout="wide",
)

st.title("🪖 Soldier Health Monitoring System")

st.caption(
    "ESP32 simulation → MQTT → Python dashboard"
)


# =====================================================
# MQTT BACKGROUND MANAGER
# =====================================================

class MQTTManager:

    def __init__(self):
        self.messages = queue.Queue(maxsize=5000)
        self.status = "Connecting"
        self.lock = threading.Lock()

        self.client = mqtt.Client(
            mqtt.CallbackAPIVersion.VERSION2,
            client_id=f"soldier-dashboard-{int(time.time())}",
        )

        self.client.on_connect = self.on_connect
        self.client.on_disconnect = self.on_disconnect
        self.client.on_message = self.on_message

        try:
            self.client.connect_async(
                BROKER,
                PORT,
                keepalive=60,
            )

            self.client.loop_start()

        except Exception as exc:
            self.status = f"Connection error: {exc}"

    def on_connect(
        self,
        client,
        userdata,
        flags,
        reason_code,
        properties,
    ):
        code = getattr(reason_code, "value", reason_code)

        if code == 0:
            with self.lock:
                self.status = "Connected"

            client.subscribe(TOPIC)

            print(f"MQTT connected; subscribed to {TOPIC}")

        else:
            with self.lock:
                self.status = f"Connection failed: {reason_code}"

            print("MQTT connection failed:", reason_code)

    def on_disconnect(
        self,
        client,
        userdata,
        disconnect_flags,
        reason_code,
        properties,
    ):
        with self.lock:
            self.status = "Disconnected"

        print("MQTT disconnected:", reason_code)

    def on_message(self, client, userdata, msg):
        try:
            payload = msg.payload.decode("utf-8")
            data = json.loads(payload)

            motion = data.get("motion", {})

            if not isinstance(motion, dict):
                motion = {}

            sample = {
                "received_at": datetime.now().strftime(
                    "%H:%M:%S"
                ),
                "device_id": data.get("device_id", "Unknown"),
                "sample_count": data.get("sample_count"),
                "heart_rate": data.get("heart_rate"),
                "spo2": data.get("spo2"),
                "temperature": data.get("body_temperature"),
                "blood_pressure": data.get("blood_pressure"),
                "alert": data.get("alert", "UNKNOWN"),
                "sos": data.get("sos", False),

                "ax": motion.get("ax", data.get("ax")),
                "ay": motion.get("ay", data.get("ay")),
                "az": motion.get("az", data.get("az")),

                "gx": motion.get("gx", data.get("gx")),
                "gy": motion.get("gy", data.get("gy")),
                "gz": motion.get("gz", data.get("gz")),

                "raw": payload,
            }

            sample["has_motion"] = all(
                sample[key] is not None
                for key in ("ax", "ay", "az", "gx", "gy", "gz")
            )

            try:
                self.messages.put_nowait(sample)

            except queue.Full:
                print("Message queue is full.")

            print("MQTT MESSAGE RECEIVED:", payload)

        except Exception as exc:
            print("Message processing error:", exc)


# =====================================================
# CREATE ONE MQTT CLIENT PER STREAMLIT SERVER
# =====================================================

@st.cache_resource
def get_mqtt_manager():
    return MQTTManager()


manager = get_mqtt_manager()


# =====================================================
# SESSION STATE
# =====================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "motion_samples" not in st.session_state:
    st.session_state.motion_samples = []

if "last_received_time" not in st.session_state:
    st.session_state.last_received_time = None


# =====================================================
# PROCESS INCOMING MESSAGES
# =====================================================

new_messages = []

while True:
    try:
        item = manager.messages.get_nowait()
        new_messages.append(item)

    except queue.Empty:
        break


for item in new_messages:

    st.session_state.history.append(item)

    if item["has_motion"]:

        motion_row = [
            float(item["ax"]),
            float(item["ay"]),
            float(item["az"]),
            float(item["gx"]),
            float(item["gy"]),
            float(item["gz"]),
        ]

        st.session_state.motion_samples.append(motion_row)

    st.session_state.last_received_time = item["received_at"]


# Limit retained data
st.session_state.history = (
    st.session_state.history[-MAX_HISTORY:]
)

# Keep the latest 128 motion samples
st.session_state.motion_samples = (
    st.session_state.motion_samples[-WINDOW_SIZE:]
)


# =====================================================
# CONNECTION STATUS
# =====================================================

left, right = st.columns(2)

with left:

    if manager.status == "Connected":
        st.success("MQTT Status: Connected")
    else:
        st.warning(f"MQTT Status: {manager.status}")

with right:
    st.write(f"**Topic:** `{TOPIC}`")


# =====================================================
# NO DATA MESSAGE
# =====================================================

history = st.session_state.history

if not history:

    st.warning(
        "Waiting for data from Wokwi. "
        "Start the ESP32 simulation and check Serial Monitor."
    )

    st.write("Expected Serial Monitor messages:")
    st.code(
        "WiFi connected!\n"
        "MQTT connected!\n"
        "DATA SENT | Sample 1"
    )


# =====================================================
# LATEST HEALTH METRICS
# =====================================================

if history:

    latest = history[-1]

    st.subheader("Latest Health Readings")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Heart Rate",
        f"{latest['heart_rate']} BPM"
        if latest["heart_rate"] is not None
        else "N/A",
    )

    col2.metric(
        "SpO₂",
        f"{latest['spo2']}%"
        if latest["spo2"] is not None
        else "N/A",
    )

    col3.metric(
        "Body Temperature",
        f"{latest['temperature']} °C"
        if latest["temperature"] is not None
        else "N/A",
    )

    col4.metric(
        "Blood Pressure",
        str(latest["blood_pressure"])
        if latest["blood_pressure"] is not None
        else "N/A",
    )

    st.write(f"**Device ID:** {latest['device_id']}")

    st.write(f"**Alert:** {latest['alert']}")

    st.write(f"**SOS:** {'ACTIVE' if latest['sos'] else 'Inactive'}")

    st.write(
        f"**Last message received:** "
        f"{st.session_state.last_received_time}"
    )


# =====================================================
# MOTION SAMPLE COLLECTION
# =====================================================

st.subheader("Motion Sample Collection")

sample_count = len(st.session_state.motion_samples)

st.progress(
    sample_count / WINDOW_SIZE,
    text=f"Collecting motion samples: {sample_count}/{WINDOW_SIZE}",
)

if sample_count >= WINDOW_SIZE:

    st.success(
        "128 motion samples collected successfully!"
    )

else:

    st.info(
        f"Waiting for {WINDOW_SIZE - sample_count} more "
        "motion samples."
    )


# =====================================================
# LIVE MOTION CHART
# =====================================================

if st.session_state.motion_samples:

    st.subheader("Live Motion Data")

    motion_df = pd.DataFrame(
        st.session_state.motion_samples,
        columns=["ax", "ay", "az", "gx", "gy", "gz"],
    )

    st.line_chart(motion_df)


# =====================================================
# MESSAGE HISTORY
# =====================================================

if history:

    st.subheader("Recent Received Messages")

    display_df = pd.DataFrame(history[-20:])

    columns_to_show = [
        "received_at",
        "sample_count",
        "heart_rate",
        "spo2",
        "temperature",
        "alert",
    ]

    st.dataframe(
        display_df[columns_to_show],
        use_container_width=True,
        hide_index=True,
    )

    with st.expander("Latest raw MQTT message"):

        st.code(
            history[-1]["raw"],
            language="json",
        )


# =====================================================
# AUTOMATIC REFRESH
# =====================================================

time.sleep(1)
st.rerun()