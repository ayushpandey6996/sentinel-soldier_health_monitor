
from pathlib import Path
import numpy as np
import tensorflow as tf

MODEL_PATH = (
    Path(__file__).resolve().parent
    / "models"
    / "activity_lstm.keras"
)

ACTIVITY_NAMES = [
    "Walking",
    "Walking Upstairs",
    "Walking Downstairs",
    "Sitting",
    "Standing",
    "Laying",
]


class LSTMActivityPredictor:
    def __init__(self):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model not found: {MODEL_PATH}"
            )

        self.model = tf.keras.models.load_model(MODEL_PATH)

        if tuple(self.model.input_shape[1:]) != (128, 6):
            raise ValueError(
                f"Expected input (128, 6), got "
                f"{self.model.input_shape[1:]}"
            )

        if self.model.output_shape[-1] != 6:
            raise ValueError("Model must have six output classes.")

    def predict_window(self, samples):
        x = np.asarray(samples, dtype=np.float32)

        if x.shape != (128, 6):
            raise ValueError(
                f"Expected shape (128, 6), got {x.shape}"
            )

        if not np.isfinite(x).all():
            raise ValueError("Motion data contains invalid values.")

        output = self.model.predict(
            x[np.newaxis, ...],
            verbose=0
        )[0]

        probabilities = np.asarray(output, dtype=np.float64)

        if (
            not np.isfinite(probabilities).all()
            or np.any(probabilities < 0)
            or np.any(probabilities > 1)
            or not np.isclose(probabilities.sum(), 1.0, atol=1e-3)
        ):
            raise ValueError(
                "Model outputs are not valid probabilities."
            )

        best = int(np.argmax(probabilities))

        return {
            "activity": ACTIVITY_NAMES[best],
            "confidence": float(probabilities[best]),
            "probabilities": {
                name: float(probabilities[i])
                for i, name in enumerate(ACTIVITY_NAMES)
            },
        }
