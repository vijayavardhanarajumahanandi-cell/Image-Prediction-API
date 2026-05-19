"""
model/train_tf.py — Train TensorFlow CNN on Intel Image Classification Dataset
Dataset: https://www.kaggle.com/datasets/puneet6060/intel-image-classification
After downloading, set DATASET_PATH below.

Run: python model/train_tf.py
Output: model/bestmodel.keras
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers, callbacks

# ─── Config ──────────────────────────────────────────────────────────────────
DATASET_PATH = "dataset"          # folder containing seg_train/ and seg_test/
IMG_SIZE = (150, 150)
BATCH_SIZE = 32
EPOCHS = 30
NUM_CLASSES = 6
MODEL_SAVE_PATH = "model/bestmodel.keras"

# ─── Data Loading ────────────────────────────────────────────────────────────
train_ds = tf.keras.utils.image_dataset_from_directory(
    os.path.join(DATASET_PATH, "seg_train", "seg_train"),
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='categorical'
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    os.path.join(DATASET_PATH, "seg_test", "seg_test"),
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='categorical'
)

# Normalize pixel values to [0, 1]
normalization_layer = layers.Rescaling(1.0 / 255)
train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))
val_ds = val_ds.map(lambda x, y: (normalization_layer(x), y))

# Performance optimization
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# ─── Model Architecture ───────────────────────────────────────────────────────
def build_model():
    model = models.Sequential([
        # Data Augmentation
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),

        # Block 1
        layers.Conv2D(32, (3, 3), activation='relu', padding='same',
                      kernel_regularizer=regularizers.l1_l2(l1=1e-5, l2=1e-4)),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.2),

        # Block 2
        layers.Conv2D(64, (3, 3), activation='relu', padding='same',
                      kernel_regularizer=regularizers.l1_l2(l1=1e-5, l2=1e-4)),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.2),

        # Block 3
        layers.Conv2D(128, (3, 3), activation='relu', padding='same',
                      kernel_regularizer=regularizers.l1_l2(l1=1e-5, l2=1e-4)),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),

        # Head
        layers.GlobalAveragePooling2D(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(NUM_CLASSES, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


model = build_model()
model.summary()

# ─── Callbacks ────────────────────────────────────────────────────────────────
cb = [
    callbacks.EarlyStopping(patience=5, restore_best_weights=True, monitor='val_accuracy'),
    callbacks.ModelCheckpoint(MODEL_SAVE_PATH, save_best_only=True, monitor='val_accuracy'),
    callbacks.ReduceLROnPlateau(factor=0.5, patience=3, monitor='val_loss')
]

# ─── Train ────────────────────────────────────────────────────────────────────
history = model.fit(
    train_ds,
    epochs=EPOCHS,
    validation_data=val_ds,
    callbacks=cb
)

print(f"\nModel saved to {MODEL_SAVE_PATH}")
print(f"Best val_accuracy: {max(history.history['val_accuracy']):.4f}")
