"""
Local GPU training script for CropGuard AI.

Mirrors notebooks/train_model.ipynb (MobileNetV2 transfer learning on the
PlantVillage / New Plant Diseases Dataset) but runs on your own machine's GPU
instead of Colab, and saves the trained model straight into the project's
model/ folder -- no manual download/upload step needed.

Usage:
    source ~/venvs/crop-guard-ai/bin/activate
    python scripts/train_local.py
    python scripts/train_local.py --batch-size 32 --initial-epochs 10 --fine-tune-epochs 5
"""
import argparse
import json
import os
from getpass import getpass

import tensorflow as tf

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(PROJECT_ROOT, "model")
IMG_SIZE = (224, 224)


def configure_gpu():
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        print("WARNING: no GPU detected -- training will run on CPU and be much slower.")
        return
    for gpu in gpus:
        # Avoid TF grabbing all VRAM upfront; important on a 6GB card.
        tf.config.experimental.set_memory_growth(gpu, True)
    print(f"Using GPU: {gpus[0].name}")


def download_dataset():
    if "KAGGLE_API_TOKEN" not in os.environ:
        os.environ["KAGGLE_API_TOKEN"] = getpass("Paste your Kaggle API token: ")

    import kagglehub

    dataset_path = kagglehub.dataset_download("vipoooool/new-plant-diseases-dataset")
    print("Dataset ready at:", dataset_path)
    return dataset_path


def locate_train_valid_dirs(dataset_path):
    import glob

    candidates = glob.glob(f"{dataset_path}/**/train", recursive=True)
    if not candidates:
        raise RuntimeError("Could not locate a train/ folder inside the downloaded dataset.")
    train_dir = candidates[0]
    valid_dir = train_dir.replace("train", "valid")
    print("TRAIN_DIR =", train_dir)
    print("VALID_DIR =", valid_dir)
    return train_dir, valid_dir


def build_datasets(train_dir, valid_dir, batch_size):
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        zoom_range=0.15,
        horizontal_flip=True,
        fill_mode="nearest",
    )
    valid_datagen = ImageDataGenerator(rescale=1.0 / 255)

    train_gen = train_datagen.flow_from_directory(
        train_dir, target_size=IMG_SIZE, batch_size=batch_size, class_mode="categorical"
    )
    valid_gen = valid_datagen.flow_from_directory(
        valid_dir, target_size=IMG_SIZE, batch_size=batch_size, class_mode="categorical", shuffle=False
    )
    return train_gen, valid_gen


def build_model(num_classes):
    from tensorflow.keras import layers, models
    from tensorflow.keras.applications import MobileNetV2

    base_model = MobileNetV2(input_shape=IMG_SIZE + (3,), include_top=False, weights="imagenet")
    base_model.trainable = False

    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation="softmax"),
    ])
    return model, base_model


def main():
    parser = argparse.ArgumentParser(description="Train CropGuard AI locally on GPU.")
    parser.add_argument("--batch-size", type=int, default=16, help="Lower this if you hit out-of-memory errors on a small GPU.")
    parser.add_argument("--initial-epochs", type=int, default=10)
    parser.add_argument("--fine-tune-epochs", type=int, default=5)
    parser.add_argument("--fine-tune-layers", type=int, default=30, help="Number of base-model layers to unfreeze for fine-tuning.")
    args = parser.parse_args()

    configure_gpu()
    os.makedirs(MODEL_DIR, exist_ok=True)

    dataset_path = download_dataset()
    train_dir, valid_dir = locate_train_valid_dirs(dataset_path)
    train_gen, valid_gen = build_datasets(train_dir, valid_dir, args.batch_size)
    num_classes = len(train_gen.class_indices)
    print("Number of classes:", num_classes)

    model, base_model = build_model(num_classes)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2),
    ]

    print(f"\n=== Initial training ({args.initial_epochs} epochs, frozen base) ===")
    model.fit(train_gen, validation_data=valid_gen, epochs=args.initial_epochs, callbacks=callbacks)

    print(f"\n=== Fine-tuning ({args.fine_tune_epochs} epochs, top {args.fine_tune_layers} layers unfrozen) ===")
    base_model.trainable = True
    fine_tune_at = len(base_model.layers) - args.fine_tune_layers
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(train_gen, validation_data=valid_gen, epochs=args.fine_tune_epochs, callbacks=callbacks)

    val_loss, val_acc = model.evaluate(valid_gen)
    print(f"\nFinal validation accuracy: {val_acc * 100:.2f}%")

    model_path = os.path.join(MODEL_DIR, "cropguard_model.h5")
    class_indices_path = os.path.join(MODEL_DIR, "class_indices.json")
    model.save(model_path)
    with open(class_indices_path, "w") as f:
        json.dump(train_gen.class_indices, f, indent=2)

    print(f"\nSaved model to {model_path}")
    print(f"Saved class indices to {class_indices_path}")


if __name__ == "__main__":
    main()
