
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report

# ==================================================
# 1. FIND UCI HAR DATASET
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"

BASE = None

# Search the project and data folders for the actual
# dataset directory containing raw inertial signals.
search_roots = [DATA_DIR, PROJECT_DIR]

for root in search_roots:
    if not root.exists():
        continue

    for signal_folder in root.rglob("Inertial Signals"):
        train_folder = signal_folder.parent
        candidate = train_folder.parent

        if (
            train_folder.name == "train"
            and (candidate / "test" / "Inertial Signals").is_dir()
        ):
            BASE = candidate
            break

    if BASE is not None:
        break

if BASE is None:
    print("\nCould not find the complete UCI HAR dataset.")
    print("Expected folder name: UCI HAR Dataset")
    print("Expected structure:")
    print("data/UCI HAR Dataset/train/Inertial Signals/")
    print("data/UCI HAR Dataset/test/Inertial Signals/")
    print("\nChecking folders containing the name UCI HAR Dataset:")

    for root in search_roots:
        if root.exists():
            for folder in root.rglob("*"):
                if folder.is_dir() and folder.name.lower() == "uci har dataset":
                    print(folder)

    raise FileNotFoundError(
        "Place the complete extracted UCI HAR Dataset inside data."
    )

print("Dataset found at:", BASE)

# ==================================================
# 2. DEFINE SENSOR SIGNALS
# ==================================================

SIGNAL_NAMES = [
    "body_acc_x",
    "body_acc_y",
    "body_acc_z",
    "body_gyro_x",
    "body_gyro_y",
    "body_gyro_z",
]

# ==================================================
# 3. LOAD RAW MOVEMENT SIGNALS
# ==================================================

def load_signals(split):
    folder = BASE / split / "Inertial Signals"
    arrays = []

    for name in SIGNAL_NAMES:
        filename = folder / f"{name}_{split}.txt"

        # Allow case differences in filenames
        if not filename.is_file():
            matches = [
                p for p in folder.iterdir()
                if p.is_file()
                and p.name.lower() == filename.name.lower()
            ] if folder.is_dir() else []

            if not matches:
                raise FileNotFoundError(
                    f"Missing sensor file: {filename}\n"
                    "Check that the full dataset was extracted."
                )

            filename = matches[0]

        arrays.append(np.loadtxt(filename))

    # Shape: number of samples, 128 time steps, 6 signals
    return np.stack(arrays, axis=-1).astype(np.float32)


# ==================================================
# 4. LOAD ACTIVITY LABELS
# ==================================================

def load_labels(split):
    folder = BASE / split
    expected = f"y_{split}.txt"

    if not folder.is_dir():
        raise FileNotFoundError(f"Missing folder: {folder}")

    matches = [
        p for p in folder.iterdir()
        if p.is_file()
        and p.name.lower() == expected.lower()
    ]

    if not matches:
        raise FileNotFoundError(
            f"Missing label file: {folder / expected}"
        )

    # Original labels are 1-6; TensorFlow uses 0-5
    return np.loadtxt(matches[0]).astype(int) - 1


# ==================================================
# 5. LOAD TRAINING AND TESTING DATA
# ==================================================

print("\nLoading training data...")
X_train = load_signals("train")
y_train = load_labels("train")

print("Loading test data...")
X_test = load_signals("test")
y_test = load_labels("test")

print("\nTraining signal shape:", X_train.shape)
print("Training label shape:", y_train.shape)
print("Testing signal shape:", X_test.shape)
print("Testing label shape:", y_test.shape)

assert len(X_train) == len(y_train)
assert len(X_test) == len(y_test)

# ==================================================
# 6. BUILD THE LSTM MODEL
# ==================================================

tf.keras.utils.set_random_seed(42)

model = tf.keras.Sequential([
    tf.keras.layers.Input(
        shape=(X_train.shape[1], X_train.shape[2])
    ),
    tf.keras.layers.LSTM(64),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dense(6, activation="softmax"),
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

print("\nModel architecture:")
model.summary()

# ==================================================
# 7. TRAIN THE MODEL
# ==================================================

print("\nTraining started...")

model.fit(
    X_train,
    y_train,
    epochs=10,
    batch_size=64,
    validation_split=0.2,
    shuffle=True,
    verbose=1,
)

# ==================================================
# 8. EVALUATE THE MODEL
# ==================================================

print("\nEvaluating on test data...")

loss, accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=0,
)

print(f"\nTest loss: {loss:.4f}")
print(f"Test accuracy: {accuracy:.4f}")

predictions = model.predict(X_test, verbose=0).argmax(axis=1)

activity_names = [
    "Walking",
    "Walking Upstairs",
    "Walking Downstairs",
    "Sitting",
    "Standing",
    "Lying Down",
]

print("\nClassification report:")

print(
    classification_report(
        y_test,
        predictions,
        labels=list(range(6)),
        target_names=activity_names,
        zero_division=0,
        digits=4,
    )
)

# ==================================================
# 9. SAVE THE TRAINED MODEL
# ==================================================

MODEL_DIR = PROJECT_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "activity_lstm.keras"

model.save(MODEL_PATH)

print("\n===================================")
print("TRAINING COMPLETED SUCCESSFULLY")
print("Model saved to:")
print(MODEL_PATH)
print("===================================")
