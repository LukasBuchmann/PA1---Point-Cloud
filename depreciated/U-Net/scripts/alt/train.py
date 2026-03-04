import tensorflow as tf
import numpy as np
from model import unet_3d
from preprocess import DataGenerator
from config import *
from sklearn.utils.class_weight import compute_class_weight
from keras.callbacks import EarlyStopping, ReduceLROnPlateau
import os

# Disable unnecessary logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# Initialize Data Generators
train_gen = DataGenerator(split='train')
val_gen = DataGenerator(split='val')

# Focal Loss Implementation
def focal_loss(gamma=2.0, alpha=0.25):
    def loss(y_true, y_pred):
        epsilon = tf.keras.backend.epsilon()
        y_pred = tf.clip_by_value(y_pred, epsilon, 1.-epsilon)
        cross_entropy = -y_true * tf.math.log(y_pred)
        loss = alpha * tf.math.pow(1.-y_pred, gamma) * cross_entropy
        return tf.reduce_mean(tf.reduce_sum(loss, axis=-1))
    return loss

# Initialize Model
model = unet_3d(
    input_shape=(GRID_SIZE, GRID_SIZE, GRID_SIZE, NUM_FEATURES),
    num_classes=len(CLASSES)
)

# Correct Class Weight Calculation
def get_class_weights(generator):
    all_labels = []
    for i in range(len(generator)):
        _, y = generator[i]
        labels = np.argmax(y, axis=-1)  # Convert one-hot to class indices
        all_labels.append(labels.flatten())  # Flatten spatial dimensions
    all_labels = np.concatenate(all_labels)
    classes = np.unique(all_labels)
    weights = compute_class_weight('balanced', classes=classes, y=all_labels)
    return dict(zip(classes, weights))

class_weights = get_class_weights(train_gen)

# Simplified Metrics
metrics = [
    'accuracy',
    tf.keras.metrics.MeanIoU(num_classes=len(CLASSES), name='mean_iou')
]

# Model Compilation
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss=focal_loss(gamma=2.0, alpha=0.25),
    metrics=metrics
)

# Callbacks
callbacks = [
    EarlyStopping(monitor='val_mean_iou', patience=10, mode='max'),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3)
]

# Training
print("\nStarting training...")
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=100,
    batch_size=BATCH_SIZE,
    callbacks=callbacks,
    class_weight=class_weights,  # Use the computed weights
    verbose=1
)

# Save model
model.save('unet3d_lidar_segmentation.keras')
print("\nTraining completed. Model saved.")

# Plotting
try:
    import matplotlib.pyplot as plt
    plt.figure(figsize=(12, 6))
    
    # Plot IoU
    plt.subplot(1, 2, 1)
    plt.plot(history.history['one_hot_mean_iou'], label='Train IoU')
    plt.plot(history.history['val_one_hot_mean_iou'], label='Val IoU')
    plt.title('IoU Metric')
    plt.ylabel('IoU')
    plt.xlabel('Epoch')
    plt.legend()
    
    # Plot Loss
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.title('Focal Loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('training_history.png')
    print("Training plots saved as training_history.png")
except ImportError:
    print("Matplotlib not available, skipping plots")

print("\nTraining script finished successfully.")