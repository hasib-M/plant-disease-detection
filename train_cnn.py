"""Baseline CNN for plant-leaf disease classification (15 classes, 128x128 input).

Note: this script reproduces the CNN setup used in the project. The exact number of
training epochs in the original Colab runs may differ, so small differences in the
final numbers are possible.
"""
import json
import os

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report
from tensorflow.keras import layers, models

IMG_SIZE = (128, 128)
BATCH = 32
BASE = "/content/split"

train_ds = tf.keras.utils.image_dataset_from_directory(
    f"{BASE}/train", image_size=IMG_SIZE, batch_size=BATCH, shuffle=True, seed=42)
val_ds = tf.keras.utils.image_dataset_from_directory(
    f"{BASE}/val", image_size=IMG_SIZE, batch_size=BATCH, shuffle=False)
test_ds = tf.keras.utils.image_dataset_from_directory(
    f"{BASE}/test", image_size=IMG_SIZE, batch_size=BATCH, shuffle=False)

class_names = train_ds.class_names
AUTOTUNE = tf.data.AUTOTUNE
train_ds, val_ds, test_ds = [d.cache().prefetch(AUTOTUNE) for d in (train_ds, val_ds, test_ds)]

# class weights = total / (num_classes * class_count)
counts = np.array([len(os.listdir(f"{BASE}/train/{c}")) for c in class_names])
class_weight = {i: counts.sum() / (len(class_names) * n) for i, n in enumerate(counts)}

augment = tf.keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.2),
    layers.RandomBrightness(0.2),
])

model = models.Sequential([
    layers.Input(shape=IMG_SIZE + (3,)),
    augment,
    layers.Rescaling(1.0 / 255),
    layers.Conv2D(32, 3, activation="relu"), layers.MaxPooling2D(),
    layers.Conv2D(64, 3, activation="relu"), layers.MaxPooling2D(),
    layers.Conv2D(128, 3, activation="relu"), layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.5),
    layers.Dense(len(class_names), activation="softmax"),
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.summary()

callbacks = [tf.keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True)]
history = model.fit(train_ds, validation_data=val_ds, epochs=40,
                    class_weight=class_weight, callbacks=callbacks)

loss, acc = model.evaluate(test_ds)
print(f"CNN test accuracy: {acc:.4f} | test loss: {loss:.4f}")

y_true = np.concatenate([y.numpy() for _, y in test_ds])
y_pred = np.argmax(model.predict(test_ds), axis=1)
print(classification_report(y_true, y_pred, target_names=class_names, digits=3))

model.save("baseline_model.keras", include_optimizer=False)
with open("class_names.json", "w") as f:
    json.dump(class_names, f)
