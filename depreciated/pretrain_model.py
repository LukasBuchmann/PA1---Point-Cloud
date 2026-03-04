


#### Model imports

## import the basic libraries
import sys
import os
import tensorflow as tf
from tensorflow import keras
import numpy as np

## import components from the training module

# Import functions for loading, augmenting and processing point clouds
from model_training.processing_tf import load_las_file, process_point_cloud_tf
from model_training.augmentation_tf import augment_point_cloud
# Import the model training orchestration
from model_training.model_training_orchestration import experiment_orchestrator
# Import the model architecture
from model_training.PointNetModel import get_point_net_model
from model_training.PreTrainedModel import get_pretrained_model


#### Define Parameters
NUM_POINTS = 1000 # Number of points to keep after downsampling
NUM_CLASSES = 3 # Number of classes in the dataset (used for one-hot encoding)
EPOCHS = 2 # Number of epochs for training

AUTOTUNE = tf.data.AUTOTUNE # Autotune so that tf can optimize the data pipeline
BUFFER_SIZE = 200 # Size of in-memory buffer
BATCH_SIZE = 20  # Batch size for training
LEARNING_RATE = 0.0005 # Learning rate for the optimizer


### Data processing and augmentation ###

folder_path = "generated_plots"
filenames = os.listdir(folder_path)

filepaths = [folder_path + "/" + filename for filename in filenames]

# Assume you have a list of file paths or identifiers
all_files = filepaths
np.random.shuffle(all_files)

# Manual split
train_files = all_files[:int(0.8 * len(all_files))]
val_files   = all_files[int(0.8 * len(all_files)):int(0.9 * len(all_files))]
test_files  = all_files[int(0.9 * len(all_files)):]

# Create datasets
train_ds = tf.data.Dataset.from_tensor_slices(train_files)
val_ds   = tf.data.Dataset.from_tensor_slices(val_files)
test_ds  = tf.data.Dataset.from_tensor_slices(test_files)

# Load in the files into the datasets
train_ds = train_ds.map(load_las_file, num_parallel_calls=AUTOTUNE).shuffle(BUFFER_SIZE)
val_ds   = val_ds.map(load_las_file, num_parallel_calls=AUTOTUNE)
test_ds  = test_ds.map(load_las_file, num_parallel_calls=AUTOTUNE)

# Configure the augmentation function to perform augmentation on the unprocessed point clouds

augmentation_fn = lambda point_cloud, class_ids : augment_point_cloud(point_cloud, class_ids,
                                              max_rotation_angle=0.2, # Rotation along the Z-axis in rad
                                              random_scaling_range=(0.8, 1.2), # scaling range for homogenous scaling
                                              annisotropic_scaling_range =(0.8, 1.2), # sacling range for anisotropic scalin
    # Standard deviation of the Gaussian noise. Since the point clouds are not scaled to a range of [0,1] yet, this has to be a bit bigger 
                                              jitter_sigma= 0.1, 
                                              jitter_clip=0.15 # Maximum value for the noise
                                              )

# Apply the augmentation function to the datasets
train_ds_augmented = train_ds.map(augmentation_fn, num_parallel_calls=AUTOTUNE)


## Next process all point clouds$
classes_to_keep = [0, 1, 2] # Classes to keep in the data (these are actually all classes anyways but o well)

preprocess_fn = lambda point_cloud, class_ids: process_point_cloud_tf(
    point_cloud, class_ids, classes_to_keep, NUM_POINTS, NUM_CLASSES)

# Apply the preprocessing function to the datasets
train_ds_augmented_mapped = train_ds_augmented.map(preprocess_fn, num_parallel_calls=AUTOTUNE)
val_ds_mapped = val_ds.map(preprocess_fn, num_parallel_calls=AUTOTUNE)
test_ds_mapped = test_ds.map(preprocess_fn, num_parallel_calls=AUTOTUNE)

# Now set the batch size and prefetch the data
augmented_train_ds = train_ds_augmented_mapped.batch(BATCH_SIZE).prefetch(tf.data.experimental.AUTOTUNE)
preprocessed_val_ds = val_ds_mapped.batch(BATCH_SIZE).prefetch(tf.data.experimental.AUTOTUNE)
preprocessed_test_ds = test_ds_mapped.batch(BATCH_SIZE).prefetch(tf.data.experimental.AUTOTUNE)

## Quick test wheter everything works

sample_1 = next(iter(augmented_train_ds))
point_cloud, labels = sample_1

point_cloud_np = point_cloud[17].numpy()
labels_np = labels[17].numpy()

import matplotlib.pyplot as plt

def plot_point_cloud(point_cloud, labels):
    # Convert point cloud to numpy array
    pc_np = point_cloud
    
    # Create a scatter plot
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Scatter points with colors based on labels
    scatter = ax.scatter(pc_np[:, 0], pc_np[:, 1], pc_np[:, 2], c=labels, cmap='viridis', s=1)
    
    # Add color bar
    plt.colorbar(scatter)
    
    # Set labels
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    
    plt.show()
# visualize_point_cloud(sample_1, labels_1)
plot_point_cloud(point_cloud_np,labels_np)

## Set up the experiment

# Define a custom loss function

def focal_loss(gamma=2., alpha=[0.25, 0.25, 1.5]):
    """ Focal Loss for multi-class classification
    Args:
        gamma (float): Focusing parameter. Default is 2.
        alpha (list): Balance parameter for each class. Default is [0.25, 0.25, 1.5].
    Returns:
        loss (function): Focal loss function.
    """
    def loss(y_true, y_pred):
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0)
        cross_entropy = -y_true * tf.math.log(y_pred)
        weight = tf.convert_to_tensor(alpha) * tf.pow(1 - y_pred, gamma)
        return tf.reduce_mean(tf.reduce_sum(weight * cross_entropy, axis=-1))
    return loss

# We give the stem class a bit of a higher weight, since it is still less frequent than the other classes
loss_fn = focal_loss(gamma = 4.0, alpha = tf.constant([1.0, 1.0, 2.0], dtype=tf.float32))

# Define the lr_schedule

# Like this the learning rate will decay 4 times per epoch
lr_schedule = keras.optimizers.schedules.ExponentialDecay(
    initial_learning_rate=LEARNING_RATE, 
    decay_steps=100,
    decay_rate=0.97,
    staircase=True
)

# Define early stopping
early_stopping = keras.callbacks.EarlyStopping(
    monitor='val_loss',  # stopps when the val loss rizes
    patience=5, # for 5 epochs
    restore_best_weights=True, # restore the best weights
    verbose=1
)

checkpoint_callback = keras.callbacks.ModelCheckpoint(
    filepath='model_checkpoint.h5',  # Path to save the model
    save_best_only=True,  # Save only the best model
    monitor='val_loss',  # Monitor validation loss
    mode='min',  # Save the model with minimum validation loss
    verbose=1
)

# Get the model 
get_pretrained_model(15)


model = get_point_net_model(NUM_POINTS,NUM_CLASSES, 0.001,0.2)

## Start model training

model, history = experiment_orchestrator(
    epochs=EPOCHS, 
    model=model, 
    loss_fn=loss_fn, 
    lr_schedule=lr_schedule,
    early_stopping=early_stopping,
    checkpoint_callback=checkpoint_callback, 
    train_dataset=augmented_train_ds, 
    val_dataset=preprocessed_val_ds
)


# export the training_history_plot

def plot_training_history(history):

    plt.figure(figsize=(12, 4))

    # Plot training & validation loss values
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    plt.tight_layout()

    # Plot training & validation accuracy values
    plt.subplot(1, 2, 2)
    plt.plot(history.history['categorical_accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_categorical_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.tight_layout()
    plt.savefig("output.png")

plot_training_history(history)