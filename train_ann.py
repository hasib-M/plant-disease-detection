"""Fully connected ANN (no convolution layers) used for comparison with the CNN.

Input is 64x64 (a 128x128 input would make the first dense layer much larger).
A first attempt with learning rate 0.001 and no batch normalization did not learn,
so this version uses batch normalization, learning rate 0.0003 and a LR schedule.
"""
import os

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report
from tensorflow.keras import layers, models

IMG = (64, 64)
BASE = "/content/split"

train_ds = tf.keras.utils.image_dataset_from_directory(
    f"{BASE}/train", image_size=IMG, batch_size=32, shuffle=True, seed=42)
val_ds = tf.keras.utils.image_dataset_from_directory(
    f"{BASE}/val", image_size=IMG, batch_size=32, shuffle=False)
test_ds = tf.keras.utils.image_dataset_from_directory(
    f"{BASE}/test", image_size=IMG, batch_size=32, shuffle=False)

class_names = train_ds.class_names
AUTO = tf.data.AUTOTUNE
train_ds, val_ds, test_ds = [d.cache().prefetch(AUTO) for d in (train_ds, val_ds, test_ds)]

counts = np.array([len(os.listdir(f"{BASE}/train/{c}")) for c in class_names])
class_weight = {i: counts.sum() / (len(class_names) * n) for i, n in enumerate(counts)}

ann = models.Sequential([
    layers.Input(shape=IMG + (3,)),
    layers.RandomFlip("horizontal_and_vertical"),
    layers.Rescaling(1.0 / 255),
    layers.Flatten(),
    layers.Dense(512), layers.BatchNormalization(), layers.Activation("relu"), layers.Dropout(0.3),
    layers.Dense(256), layers.BatchNormalization(), layers.Activation("relu"), layers.Dropout(0.3),
    layers.Dense(128), layers.BatchNormalization(), layers.Activation("relu"),
    layers.Dense(len(class_names), activation="softmax"),
])
ann.compile(optimizer=tf.keras.optimizers.Adam(3e-4),
            loss="sparse_categorical_crossentropy", metrics=["accuracy"])
ann.summary()

callbacks = [
    tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5),
    tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
]
ann.fit(train_ds, validation_data=val_ds, epochs=40, class_weight=class_weight, callbacks=callbacks)

loss, acc = ann.evaluate(test_ds)
print(f"ANN test accuracy: {acc:.4f} | test loss: {loss:.4f}")

y_true = np.concatenate([y.numpy() for _, y in test_ds])
y_pred = np.argmax(ann.predict(test_ds), axis=1)
print(classification_report(y_true, y_pred, target_names=class_names, digits=3, zero_division=0))

ann.save("ann_model.keras", include_optimizer=False)
