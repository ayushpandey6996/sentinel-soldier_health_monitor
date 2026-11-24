
import numpy as np
import tensorflow as tf
from pathlib import Path

# Load your trained TensorFlow model
MODEL_PATH = Path("models/activity_lstm.keras")

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH.resolve()}"
    )

model = tf.keras.models.load_model(MODEL_PATH)

print("TensorFlow version:", tf.__version__)
print("Model loaded successfully!")
print("Model input shape:", model.input_shape)
print("Model output shape:", model.output_shape)

# Standard UCI HAR activity labels.
# Verify that these match the order used when training your model.
LABELS = [
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING",
]


def predict_activity(sequence):
    """
    Predict activity from a sequence of 128 time steps
    and six sensor features.

    The sequence must use the exact feature order and
    preprocessing used to train the model.
    """
    sequence = np.asarray(sequence, dtype=np.float32)

    if sequence.shape != (128, 6):
        raise ValueError(
            f"Expected (128, 6), got {sequence.shape}"
        )

    # Batch dimension: (1, 128, 6)
    x = np.expand_dims(sequence, axis=0)

    predictions = model.predict(x, verbose=0)[0]
    predicted_index = int(np.argmax(predictions))

    return {
        "activity": (
            LABELS[predicted_index]
            if predicted_index < len(LABELS)
            else f"CLASS_{predicted_index}"
        ),
        "confidence": float(predictions[predicted_index]),
        "probabilities": predictions,
    }


def create_test_sequence(
    accel_x, accel_y, accel_z,
    gyro_x, gyro_y, gyro_z
):
    """
    Build a constant synthetic sensor sequence.

    WARNING:
    This is only a software smoke test. Constant synthetic
    values do not represent realistic human activity.
    Values must use the same units, scaling, and feature
    order as the original training dataset.
    """
    sample = np.array(
        [accel_x, accel_y, accel_z,
         gyro_x, gyro_y, gyro_z],
        dtype=np.float32,
    )

    return np.tile(sample, (128, 1))


# Five synthetic sensor test inputs.
# Replace these values with correctly preprocessed sensor
# samples for meaningful activity classification.
test_cases = [
    (
        "TC01 - Low angular movement",
        create_test_sequence(0.0, 0.0, 1.0, 0.01, 0.01, 0.01),
    ),
    (
        "TC02 - Moderate angular movement",
        create_test_sequence(0.1, 0.2, 0.9, 0.2, 0.1, 0.3),
    ),
    (
        "TC03 - Strong angular movement",
        create_test_sequence(0.2, 0.3, 0.8, 0.8, 0.6, 0.5),
    ),
    (
        "TC04 - Different rotation axis",
        create_test_sequence(0.3, 0.1, 0.9, 0.1, 0.9, 0.2),
    ),
    (
        "TC05 - High angular movement",
        create_test_sequence(0.4, 0.2, 0.7, 1.5, 1.0, 0.8),
    ),
]

print("\nTENSORFLOW GYROSCOPE/ACTIVITY TESTS")
print("=" * 55)

for name, sequence in test_cases:
    result = predict_activity(sequence)

    print(f"\n{name}")
    print("Predicted activity:", result["activity"])
    print(f"Model confidence: {result['confidence']:.2%}")
    print("Class probabilities:",
          np.round(result["probabilities"], 4))

print("\nAll five predictions completed.")

