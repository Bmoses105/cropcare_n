import argparse
import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.metrics import classification_report, confusion_matrix

# 9 target crop/disease classes matching the project specification
CLASS_NAMES = [
    "Cassava Mosaic Disease (CMD)",
    "Cassava Brown Streak Disease (CBSD)",
    "Healthy Cassava",
    "Southern Maize Rust",
    "Northern Corn Leaf Blight",
    "Healthy Maize",
    "Tomato Early Blight",
    "Tomato Late Blight",
    "Healthy Tomato",
]

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 50


def build_cnn_model(num_classes: int = len(CLASS_NAMES), backbone: str = "mobilenet_v2") -> tf.keras.Model:
    """
    Builds a 224x224x3 CNN model with data augmentation and softmax classification
    for early crop disease detection across Cassava, Maize, and Tomato.
    """
    inputs = layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3), name="leaf_image")

    # On-the-fly augmentation to improve robustness against lighting, angle, and background variation
    augmented = layers.Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomRotation(0.20),
            layers.RandomZoom(0.15),
            layers.RandomContrast(0.15),
        ],
        name="field_augmentation",
    )(inputs)

    if backbone == "custom_cnn":
        x = layers.Conv2D(32, (3, 3), padding="same", activation="relu")(augmented)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2, 2))(x)

        x = layers.Conv2D(64, (3, 3), padding="same", activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2, 2))(x)

        x = layers.Conv2D(128, (3, 3), padding="same", activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2, 2))(x)

        x = layers.Conv2D(256, (3, 3), padding="same", activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.GlobalAveragePooling2D()(x)
    else:
        base_model = tf.keras.applications.MobileNetV2(
            input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
            include_top=False,
            weights="imagenet",
        )
        base_model.trainable = False
        x = base_model(augmented, training=False)
        x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dropout(0.30)(x)
    x = layers.Dense(160, activation="relu")(x)
    x = layers.Dropout(0.20)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="disease_probabilities")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="CropCare_CNN")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def prepare_datasets(dataset_dir: Path, batch_size: int = BATCH_SIZE):
    train_dir = dataset_dir / "train"
    val_dir = dataset_dir / "val"
    test_dir = dataset_dir / "test"

    for p in (train_dir, val_dir, test_dir):
        if not p.exists():
            raise FileNotFoundError(f"Expected dataset split directory not found: {p}")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        labels="inferred",
        label_mode="int",
        class_names=CLASS_NAMES,
        image_size=IMG_SIZE,
        batch_size=batch_size,
        shuffle=True,
        seed=42,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        labels="inferred",
        label_mode="int",
        class_names=CLASS_NAMES,
        image_size=IMG_SIZE,
        batch_size=batch_size,
        shuffle=False,
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        labels="inferred",
        label_mode="int",
        class_names=CLASS_NAMES,
        image_size=IMG_SIZE,
        batch_size=batch_size,
        shuffle=False,
    )

    rescaler = layers.Rescaling(1.0 / 255.0)
    train_ds = train_ds.map(lambda x, y: (rescaler(x), y), num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.map(lambda x, y: (rescaler(x), y), num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)
    test_ds = test_ds.map(lambda x, y: (rescaler(x), y), num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)

    return train_ds, val_ds, test_ds


def train_model(
    dataset_dir: str = "dataset",
    output_dir: str = "cropcare_training/artifacts",
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    backbone: str = "mobilenet_v2",
    fine_tune_epochs: int = 10,
):
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds, test_ds = prepare_datasets(Path(dataset_dir), batch_size=batch_size)
    model = build_cnn_model(num_classes=len(CLASS_NAMES), backbone=backbone)
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=7,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.3,
            patience=3,
            min_lr=1e-6,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(out_path / "best_checkpoint.weights.h5"),
            monitor="val_accuracy",
            save_best_only=True,
            save_weights_only=True,
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
    )

    # Optional fine-tuning of upper backbone layers for transfer learning
    if backbone == "mobilenet_v2" and fine_tune_epochs > 0:
        for layer in model.layers:
            if isinstance(layer, tf.keras.Model):
                layer.trainable = True
                for sub_layer in layer.layers[:-30]:
                    sub_layer.trainable = False
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        ft_history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=fine_tune_epochs,
            callbacks=callbacks,
        )
        for k, v in ft_history.history.items():
            history.history.setdefault(k, []).extend(v)

    # Save trained model in .h5 format expected by the web backend
    h5_model_path = out_path / "crop_disease_model.h5"
    model.save(str(h5_model_path))

    # Evaluate on independent test set
    y_true, y_pred = [], []
    for images, labels in test_ds:
        probs = model.predict(images, verbose=0)
        y_true.extend(labels.numpy().tolist())
        y_pred.extend(np.argmax(probs, axis=1).tolist())

    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES)))).tolist()

    metrics_payload = {
        "class_names": CLASS_NAMES,
        "test_samples": len(y_true),
        "classification_report": report_dict,
        "confusion_matrix": cm,
        "training_history": {k: [float(x) for x in v] for k, v in history.history.items()},
    }
    (out_path / "evaluation_metrics.json").write_text(json.dumps(metrics_payload, indent=2))
    (out_path / "classification_report.txt").write_text(report_text)
    (out_path / "labels.json").write_text(json.dumps(CLASS_NAMES, indent=2))

    print("\n=== Independent Test Classification Report ===")
    print(report_text)
    print(f"Saved model to: {h5_model_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train CropCare NG CNN model")
    parser.add_argument("--dataset-dir", default="dataset", help="Path to folder containing train/, val/, test/")
    parser.add_argument("--output-dir", default="cropcare_training/artifacts", help="Directory for model & reports")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Initial training epochs (default: 50)")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Batch size (default: 32)")
    parser.add_argument("--backbone", choices=["mobilenet_v2", "custom_cnn"], default="mobilenet_v2")
    parser.add_argument("--fine-tune-epochs", type=int, default=10)
    args = parser.parse_args()

    train_model(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        backbone=args.backbone,
        fine_tune_epochs=args.fine_tune_epochs,
    )
