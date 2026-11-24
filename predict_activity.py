
from pathlib import Path

import numpy as np
from tensorflow.keras.models import load_model

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "activity_lstm.keras"

DATASET_DIRS = [
    PROJECT_DIR / "data" / "UCI HAR Dataset",
    PROJECT_DIR / "UCI HAR Dataset",
]

SIGNAL_NAMES = [
    "body_acc_x",
    "body_acc_y",
    "body_acc_z",
    "body_gyro_x",
    "body_gyro_y",
    "body_gyro_z",
]

ACTIVITY_NAMES = {
    1: "Walking",
    2: "Walking Upstairs",
    3: "Walking Downstairs",
    4: "Sitting",
    5: "Standing",
    6: "Lying Down",
}


def find_dataset():
    for root in DATASET_DIRS:
        if (root / "test" / "Inertial Signals").is_dir():
            return root

    raise FileNotFoundError(
        "UCI HAR dataset not found. Check the data folder."
    )


def load_test_windows(dataset_dir):
    signal_dir = dataset_dir / "test" / "Inertial Signals"
    signals = []

    for name in SIGNAL_NAMES:
        path = signal_dir / f"{name}_test.txt"

        if not path.exists():
            raise FileNotFoundError(f"Missing file: {path}")

        signals.append(np.loadtxt(path))

    # Shape: windows x 128 time steps x 6 channels
    return np.stack(signals, axis=-1)


class ActivityPredictor:
    def __init__(self):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Trained model not found: {MODEL_PATH}"
            )

        self.model = load_model(MODEL_PATH)
        self.windows = load_test_windows(find_dataset())
        self.index = 0

    def predict_next(self):
        window = self.windows[self.index % len(self.windows)]
        self.index += 1

        probabilities = self.model.predict(
            window[np.newaxis, ...],
            verbose=0,
        )[0]

        class_index = int(np.argmax(probabilities)) + 1

        return {
            "movement": ACTIVITY_NAMES[class_index],
            "confidence": float(np.max(probabilities)),
        }


if __name__ == "__main__":
    predictor = ActivityPredictor()
    print("Test prediction:", predictor.predict_next())
