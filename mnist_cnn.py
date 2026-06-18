# Handwritten Digit Recognition using CNN
# Author: Aman Trivedi
# MNIST is kind of the "Hello World" of deep learning but building
# a proper CNN from scratch really helped me understand how layers work.
# Took a few tries to get the architecture right!

import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# TensorFlow / Keras
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

print(f"TensorFlow version: {tf.__version__}")


# ─────────────────────────────────────────────
# Step 1: Load and Explore the MNIST Dataset
# ─────────────────────────────────────────────

print("\nLoading MNIST dataset...")

(X_train, y_train), (X_test, y_test) = keras.datasets.mnist.load_data()

print(f"Training images : {X_train.shape}")
print(f"Test images     : {X_test.shape}")
print(f"Pixel value range: {X_train.min()} to {X_train.max()}")

# let's see what the digits look like
fig, axes = plt.subplots(2, 5, figsize=(12, 5))
for i, ax in enumerate(axes.flatten()):
    ax.imshow(X_train[i], cmap='gray')
    ax.set_title(f"Label: {y_train[i]}", fontsize=11)
    ax.axis('off')
plt.suptitle('Sample MNIST Digits', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('sample_digits.png', dpi=150)
plt.show()
print("Sample digits saved as sample_digits.png")


# ─────────────────────────────────────────────
# Step 2: Preprocessing
# ─────────────────────────────────────────────

print("\nPreprocessing data...")

# Normalize pixel values to [0, 1] — really important for training stability
X_train = X_train.astype('float32') / 255.0
X_test  = X_test.astype('float32')  / 255.0

# Reshape to add channel dimension (needed for Conv2D layers)
# (samples, 28, 28) → (samples, 28, 28, 1)
X_train = X_train.reshape(-1, 28, 28, 1)
X_test  = X_test.reshape(-1, 28, 28, 1)

# One-hot encode labels
y_train_cat = to_categorical(y_train, num_classes=10)
y_test_cat  = to_categorical(y_test,  num_classes=10)

print(f"X_train shape after reshape: {X_train.shape}")
print(f"y_train shape after encoding: {y_train_cat.shape}")


# ─────────────────────────────────────────────
# Step 3: Data Augmentation
# ─────────────────────────────────────────────

# Augmentation helps the model generalize better
# (slight rotations and shifts simulate real handwriting variation)
datagen = keras.preprocessing.image.ImageDataGenerator(
    rotation_range=8,
    width_shift_range=0.08,
    height_shift_range=0.08,
    zoom_range=0.08
)
datagen.fit(X_train)
print("\nData augmentation configured.")


# ─────────────────────────────────────────────
# Step 4: Build the CNN Model
# ─────────────────────────────────────────────

print("\nBuilding CNN model...")

# I tried a few different architectures — this one gave the best results
# The key insight was adding BatchNormalization after Conv layers
model = models.Sequential([

    # Block 1
    layers.Conv2D(32, (3, 3), padding='same', input_shape=(28, 28, 1)),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.Conv2D(32, (3, 3), padding='same'),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.MaxPooling2D(pool_size=(2, 2)),
    layers.Dropout(0.25),

    # Block 2
    layers.Conv2D(64, (3, 3), padding='same'),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.Conv2D(64, (3, 3), padding='same'),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.MaxPooling2D(pool_size=(2, 2)),
    layers.Dropout(0.25),

    # Fully Connected
    layers.Flatten(),
    layers.Dense(256),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.Dropout(0.5),

    # Output layer (10 digits)
    layers.Dense(10, activation='softmax')
], name='Digit_CNN')

model.summary()


# ─────────────────────────────────────────────
# Step 5: Compile the Model
# ─────────────────────────────────────────────

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Callbacks — EarlyStopping saves time, ReduceLROnPlateau helps fine-tuning
callbacks = [
    EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6, verbose=1)
]


# ─────────────────────────────────────────────
# Step 6: Train the Model
# ─────────────────────────────────────────────

print("\nTraining the model (this may take a few minutes)...")

history = model.fit(
    datagen.flow(X_train, y_train_cat, batch_size=128),
    epochs=25,
    validation_data=(X_test, y_test_cat),
    callbacks=callbacks,
    verbose=1
)


# ─────────────────────────────────────────────
# Step 7: Evaluate
# ─────────────────────────────────────────────

test_loss, test_acc = model.evaluate(X_test, y_test_cat, verbose=0)
print(f"\nTest Accuracy : {test_acc * 100:.2f}%")
print(f"Test Loss     : {test_loss:.4f}")


# ─────────────────────────────────────────────
# Step 8: Plot Training History
# ─────────────────────────────────────────────

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

ax1.plot(history.history['accuracy'],     label='Train Accuracy', color='royalblue', linewidth=2)
ax1.plot(history.history['val_accuracy'], label='Val Accuracy',   color='tomato',    linewidth=2)
ax1.set_title('Model Accuracy', fontsize=13, fontweight='bold')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Accuracy')
ax1.legend()
ax1.grid(alpha=0.3)

ax2.plot(history.history['loss'],     label='Train Loss', color='royalblue', linewidth=2)
ax2.plot(history.history['val_loss'], label='Val Loss',   color='tomato',    linewidth=2)
ax2.set_title('Model Loss', fontsize=13, fontweight='bold')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Loss')
ax2.legend()
ax2.grid(alpha=0.3)

plt.suptitle('CNN Training History — MNIST', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('training_history.png', dpi=150)
plt.show()
print("Training history saved as training_history.png")


# ─────────────────────────────────────────────
# Step 9: Visualize Predictions
# ─────────────────────────────────────────────

predictions = model.predict(X_test[:10], verbose=0)
pred_labels = np.argmax(predictions, axis=1)

fig, axes = plt.subplots(2, 5, figsize=(13, 6))
for i, ax in enumerate(axes.flatten()):
    ax.imshow(X_test[i].reshape(28, 28), cmap='gray')
    color = 'green' if pred_labels[i] == y_test[i] else 'red'
    ax.set_title(f"Pred: {pred_labels[i]}  |  True: {y_test[i]}", color=color, fontsize=10)
    ax.axis('off')
plt.suptitle('Model Predictions (Green = Correct, Red = Wrong)', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('predictions.png', dpi=150)
plt.show()
print("Predictions saved as predictions.png")


# ─────────────────────────────────────────────
# Step 10: Save the model
# ─────────────────────────────────────────────

model.save('mnist_cnn_model.h5')
print("\nModel saved as mnist_cnn_model.h5")
print("Done! 🎉")
