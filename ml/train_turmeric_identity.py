import csv
import numpy as np
import tensorflow as tf

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

BASE = Path("dataset/turmeric_validation")
MODEL_DIR = Path("ml/models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
SEED = 42

# Load manifest
with (BASE / "identity_manifest.csv").open(encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

train_rows = [r for r in rows if r["split"] == "train"]
test_rows = [r for r in rows if r["split"] == "test"]

# Reserve validation data from training only
train_rows, val_rows = train_test_split(
    train_rows,
    test_size=0.20,
    random_state=SEED,
    stratify=[r["label"] for r in train_rows]
)

def load_image(path, label):
    image = tf.io.read_file(path)
    image = tf.image.decode_image(image, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, IMAGE_SIZE)
    return image, tf.cast(label, tf.float32)

def make_dataset(records, training=False):
    paths = [r["path"] for r in records]
    labels = [1 if r["label"] == "TURMERIC" else 0 for r in records]

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)

    if training:
        ds = ds.shuffle(len(records), seed=SEED)

    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

train_ds = make_dataset(train_rows, True)
val_ds = make_dataset(val_rows)
test_ds = make_dataset(test_rows)

# Balance the two classes during training
y_train = np.array([1 if r["label"] == "TURMERIC" else 0 for r in train_rows])
weights = compute_class_weight(
    class_weight="balanced",
    classes=np.array([0, 1]),
    y=y_train
)
class_weights = {0: weights[0], 1: weights[1]}

# EfficientNetB0 feature extractor
augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.08),
    tf.keras.layers.RandomZoom(0.10),
    tf.keras.layers.RandomContrast(0.10),
])

base = tf.keras.applications.EfficientNetB0(
    include_top=False,
    weights="imagenet",
    input_shape=(224, 224, 3)
)
base.trainable = False

inputs = tf.keras.Input(shape=(224, 224, 3))
x = augmentation(inputs)
x = base(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.35)(x)
outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)

model = tf.keras.Model(inputs, outputs)
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
    loss="binary_crossentropy",
    metrics=["accuracy", tf.keras.metrics.AUC(name="auc")]
)

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=4, restore_best_weights=True
    ),
    tf.keras.callbacks.ModelCheckpoint(
        str(MODEL_DIR / "turmeric_identity_best.keras"),
        monitor="val_loss", save_best_only=True
    )
]

print("Training:", len(train_rows))
print("Validation:", len(val_rows))
print("Test:", len(test_rows))
print("Starting training...")

model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=15,
    class_weight=class_weights,
    callbacks=callbacks
)

# Evaluate once on the held-out test set
model = tf.keras.models.load_model(
    MODEL_DIR / "turmeric_identity_best.keras"
)

probabilities = model.predict(test_ds).ravel()
actual = np.array([
    1 if r["label"] == "TURMERIC" else 0 for r in test_rows
])
predicted = (probabilities >= 0.5).astype(int)

print("\nTEST RESULTS")
print(classification_report(
    actual, predicted,
    labels=[0, 1],
    target_names=["NOT_TURMERIC", "TURMERIC"],
    zero_division=0
))
print("Confusion matrix:")
print(confusion_matrix(actual, predicted, labels=[0, 1]))
print("ROC-AUC:", round(roc_auc_score(actual, probabilities), 4))

print("\nSaved model:", MODEL_DIR / "turmeric_identity_best.keras")
