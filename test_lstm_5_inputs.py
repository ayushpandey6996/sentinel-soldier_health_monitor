"""
Run five LSTM activity predictions using five separate 128x6 input windows.

Usage:
    python test_lstm_5_inputs.py

IMPORTANT:
- This creates synthetic demonstration inputs, not real UCI HAR test samples.
- To evaluate accuracy, replace the demo windows with five held-out, correctly
  preprocessed samples from your actual test dataset.
"""
import numpy as np
from lstm_bridge import LSTMActivityPredictor

WINDOW_SIZE = 128
CHANNELS = 6

def make_demo_windows():
    """Create five distinct synthetic windows for a smoke test only."""
    rng = np.random.default_rng(42)
    windows = []

    # Each demo window is different, but these signals are NOT guaranteed
    # to match the model's training distribution or preprocessing.
    for i in range(5):
        x = np.zeros((WINDOW_SIZE, CHANNELS), dtype=np.float32)

        # Small baseline noise on all six channels.
        x += rng.normal(0, 0.03, size=x.shape).astype(np.float32)

        t = np.arange(WINDOW_SIZE, dtype=np.float32)
        if i == 0:       # demo: periodic motion
            x[:, 0] += 0.4 * np.sin(2 * np.pi * t / 24)
            x[:, 1] += 0.2 * np.sin(2 * np.pi * t / 24 + 0.5)
            x[:, 2] += 0.1 * np.cos(2 * np.pi * t / 24)
            x[:, 3] += 0.15 * np.sin(2 * np.pi * t / 24)
        elif i == 1:     # demo: quicker periodic motion
            x[:, 0] += 0.8 * np.sin(2 * np.pi * t / 12)
            x[:, 1] += 0.5 * np.sin(2 * np.pi * t / 12 + 0.5)
            x[:, 4] += 0.25 * np.cos(2 * np.pi * t / 12)
        elif i == 2:     # demo: mostly stable signal
            x[:, 2] += 0.1
        elif i == 3:     # demo: another periodic pattern
            x[:, 1] += 0.3 * np.sin(2 * np.pi * t / 32)
            x[:, 5] += 0.12 * np.cos(2 * np.pi * t / 32)
        else:            # demo: varied signal
            x += rng.normal(0, 0.12, size=x.shape).astype(np.float32)

        windows.append(x)

    return windows

def main():
    predictor = LSTMActivityPredictor()
    windows = make_demo_windows()

    print("\nLSTM — FIVE INPUT SMOKE TEST")
    print("These are synthetic demo windows, not accuracy measurements.\n")

    for idx, window in enumerate(windows, start=1):
        result = predictor.predict_window(window)

        print(f"Input {idx}: shape={window.shape}")
        print(f"  Predicted activity: {result['activity']}")
        print(f"  Model confidence:   {result['confidence']:.4f} "
              f"({result['confidence'] * 100:.2f}%)")
        print("  Class probabilities:")

        for activity, probability in result["probabilities"].items():
            print(f"    {activity:20s} {probability:.4f} "
                  f"({probability * 100:.2f}%)")
        print()

if __name__ == "__main__":
    main()
