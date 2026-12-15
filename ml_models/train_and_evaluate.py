import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras import layers, models

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 50
NUM_CLASSES = 9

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


def build_cnn_model(num_classes=NUM_CLASSES):
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = layers.Input(shape=(224, 224, 3))
    x = layers.RandomFlip("horizontal_and_vertical")(inputs)
    x = layers.RandomRotation(0.2)(x)
    x = layers.RandomZoom(0.15)(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu")(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_and_evaluate(dataset_dir: str, output_model_path: str = "ml_models/crop_disease_model.h5"):
    data_path = Path(dataset_dir)
    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_path / "train",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        data_path / "val",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        data_path / "test",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=False,
    )

    norm = layers.Rescaling(1.0 / 255)
    train_ds = train_ds.map(lambda x, y: (norm(x), y)).prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.map(lambda x, y: (norm(x), y)).prefetch(tf.data.AUTOTUNE)
    test_ds = test_ds.map(lambda x, y: (norm(x), y)).prefetch(tf.data.AUTOTUNE)

    model = build_cnn_model()
    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(factor=0.3, patience=3),
    ]

    model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks)

    Path(output_model_path).parent.mkdir(parents=True, exist_ok=True)
    model.save(output_model_path)

    # Independent Test Set Evaluation
    y_true, y_pred = [], []
    for images, labels in test_ds:
        probs = model.predict(images, verbose=0)
        y_true.extend(labels.numpy().tolist())
        y_pred.extend(np.argmax(probs, axis=1).tolist())

    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, output_dict=True)
    cm = confusion_matrix(y_true, y_pred).tolist()

    eval_summary = {
        "classification_report": report,
        "confusion_matrix": cm,
    }
    Path("ml_models/evaluation_metrics.json").write_text(json.dumps(eval_summary, indent=2))
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4))


if __name__ == "__main__":
    train_and_evaluate("dataset")