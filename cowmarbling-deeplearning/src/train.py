"""Train a ResNet50-based beef marbling classifier."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.preprocessing.image import ImageDataGenerator

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("models/cow_marbling_resnet.keras"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--validation-split", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--weights", choices=("imagenet", "none"), default="imagenet")
    return parser.parse_args()

def build_model(image_size: int, class_count: int, weights: str) -> tf.keras.Model:
    base = ResNet50(weights=None if weights == "none" else weights, include_top=False, input_shape=(image_size, image_size, 3))
    base.trainable = False
    inputs = tf.keras.Input(shape=(image_size, image_size, 3))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(class_count, activation="softmax")(x)
    model = models.Model(inputs, outputs)
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model

def main() -> None:
    args = parse_args()
    if not args.data_dir.is_dir(): raise FileNotFoundError(f"Dataset directory not found: {args.data_dir}")
    if not 0 < args.validation_split < 1: raise ValueError("--validation-split must be between 0 and 1.")
    tf.keras.utils.set_random_seed(args.seed)
    train_generator = ImageDataGenerator(rescale=1 / 255, rotation_range=20, width_shift_range=.2, height_shift_range=.2, shear_range=.2, zoom_range=.2, horizontal_flip=True, validation_split=args.validation_split)
    validation_generator = ImageDataGenerator(rescale=1 / 255, validation_split=args.validation_split)
    common = dict(directory=str(args.data_dir), target_size=(args.image_size, args.image_size), batch_size=args.batch_size, class_mode="categorical", seed=args.seed)
    train_data = train_generator.flow_from_directory(subset="training", shuffle=True, **common)
    validation_data = validation_generator.flow_from_directory(subset="validation", shuffle=False, **common)
    if train_data.num_classes < 2: raise ValueError("The dataset must contain at least two class directories.")
    if train_data.samples == 0 or validation_data.samples == 0: raise ValueError("Both splits need at least one image.")
    model = build_model(args.image_size, train_data.num_classes, args.weights)
    model.fit(train_data, validation_data=validation_data, epochs=args.epochs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.output)
    labels_path = args.output.with_suffix(".labels.json")
    labels = [name for name, _ in sorted(train_data.class_indices.items(), key=lambda item: item[1])]
    labels_path.write_text(json.dumps(labels, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Model saved to: {args.output}")
    print(f"Class labels saved to: {labels_path}")

if __name__ == "__main__": main()
