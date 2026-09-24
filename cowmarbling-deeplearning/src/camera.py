"""Run live beef marbling classification from a camera feed."""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import cv2
import numpy as np
from tensorflow.keras.models import load_model

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--labels", type=Path, help="Defaults to the model's .labels.json file.")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--interval", type=float, default=.1)
    parser.add_argument("--brightness-threshold", type=int, default=200)
    parser.add_argument("--min-area", type=int, default=500)
    return parser.parse_args()

def largest_bright_region(frame: np.ndarray, threshold: int, min_area: int):
    brightness = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[:, :, 2]
    _, mask = cv2.threshold(brightness, threshold, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return max((c for c in contours if cv2.contourArea(c) >= min_area), key=cv2.contourArea, default=None)

def main() -> None:
    args = parse_args()
    if args.interval <= 0: raise ValueError("--interval must be greater than zero.")
    if not args.model.is_file(): raise FileNotFoundError(f"Model file not found: {args.model}")
    labels_path = args.labels or args.model.with_suffix(".labels.json")
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    if not isinstance(labels, list) or not all(isinstance(label, str) for label in labels): raise ValueError(f"Invalid class-label file: {labels_path}")
    model = load_model(args.model)
    input_height, input_width = model.input_shape[1:3]
    camera = cv2.VideoCapture(args.camera_index)
    if not camera.isOpened(): raise RuntimeError(f"Unable to open camera index {args.camera_index}.")
    print("Camera opened. Press 'q' in the video window to quit.")
    last_time, label = 0.0, "Searching..."
    try:
        while True:
            ok, frame = camera.read()
            if not ok: break
            display = frame.copy()
            contour = largest_bright_region(frame, args.brightness_threshold, args.min_area)
            if contour is not None:
                x, y, width, height = cv2.boundingRect(contour)
                cv2.rectangle(display, (x, y), (x + width, y + height), (0, 0, 255), 2)
                if time.monotonic() - last_time >= args.interval:
                    roi = frame[y:y + height, x:x + width]
                    batch = np.expand_dims(cv2.resize(roi, (input_width, input_height)).astype("float32") / 255, axis=0)
                    probabilities = model.predict(batch, verbose=0)[0]
                    index = int(np.argmax(probabilities))
                    if index >= len(labels): raise ValueError("Model output count does not match class-label count.")
                    label, last_time = f"{labels[index]} ({probabilities[index]:.1%})", time.monotonic()
                    print(f"Prediction: {label}")
                cv2.putText(display, label, (x, max(25, y - 10)), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 255), 2)
            cv2.imshow("Marbling Detection", display)
            if cv2.waitKey(1) & 0xFF == ord("q"): break
    finally:
        camera.release()
        cv2.destroyAllWindows()

if __name__ == "__main__": main()
