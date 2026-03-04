


#### Model imports

## import the basic libraries
import sys
import os
import tensorflow as tf
from tensorflow import keras
import numpy as np



sys.path.append(os.path.abspath(".."))
## import components from the training module

# Import functions for loading, augmenting and processing point clouds
from model_training.processing_tf import load_las_file, process_point_cloud_tf
from model_training.augmentation_tf import augment_point_cloud, random_crop_with_labels 
# Import the model training orchestration
from model_training.model_training_orchestration import experiment_orchestrator
# Import the model architecture
from model_training.PointNetSmall import get_point_net_small

from model_training.visualisation import (plot_multiple_confusion_matrices, 
     visualize_random_point_cloud_from_batch, 
     compute_confusion_matrix,
     plot_recall_and_precision,
     plot_loss_and_accuracy
     )

#### Define Parameters
NUM_POINTS = 7000 # Number of points to keep after downsampling
NUM_CLASSES = 3 # Number of classes in the dataset (used for one-hot encoding)
EPOCHS = 40 # Number of epochs for training
AUTOTUNE = tf.data.AUTOTUNE # Autotune so that tf can optimize the data pipeline
BUFFER_SIZE = 200 # Size of in-memory buffer
BATCH_SIZE = 32  # Batch size for training
LEARNING_RATE = 0.0001 # Learning rate for the optimizer
#### Parameters for fine tuning
BUFFER_SIZE_FINE_TUNE = 30 # Size of in-memory buffer
BATCH_SIZE_FINE_TUNE = 16  # Batch size for training
N_LAYERS_NOT_FROZEN = 15
LEARNING_RATE_FINE_TUNE = 0.001
EPOCHS_FINE_TUNE = 100
### Data processing and augmentation ###

folder_path = "../GENERATED_PLOTS"
filenames = os.listdir(folder_path)

filepaths = [folder_path + "/" + filename for filename in filenames]

# Assume you have a list of file paths or identifiers
all_files = filepaths
np.random.shuffle(all_files)

# Manual split
train_files = all_files[:int(0.7 * len(all_files))]
val_files   = all_files[int(0.7 * len(all_files)):int(0.9 * len(all_files))]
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
val_ds_mapped = val_ds.map(random_crop_with_labels,num_parallel_calls=AUTOTUNE)


## Next process all point clouds$
classes_to_keep = [0, 1, 2] # Classes to keep in the data (these are actually all classes anyways but o well)

preprocess_fn = lambda point_cloud, class_ids: process_point_cloud_tf(
    point_cloud, class_ids, classes_to_keep, NUM_POINTS, NUM_CLASSES)

# Apply the preprocessing function to the datasets
train_ds_augmented_mapped = train_ds_augmented.map(preprocess_fn, num_parallel_calls=AUTOTUNE)
val_ds_mapped = val_ds_mapped.map(preprocess_fn, num_parallel_calls=AUTOTUNE)
test_ds_mapped = test_ds.map(preprocess_fn, num_parallel_calls=AUTOTUNE)

# Now set the batch size and prefetch the data
augmented_train_ds = train_ds_augmented_mapped.batch(BATCH_SIZE).prefetch(tf.data.experimental.AUTOTUNE)
preprocessed_val_ds = val_ds_mapped.batch(BATCH_SIZE).prefetch(tf.data.experimental.AUTOTUNE)
preprocessed_test_ds = test_ds_mapped.batch(BATCH_SIZE).prefetch(tf.data.experimental.AUTOTUNE)

## Set up the experiment

# Get the class weights for focal loss



def get_class_weights(dataset, n_batches):
    """
    Function to calculate the class weights for the dataset

    Parameters
    ----------
    labels : tf.Tensor
        Tensor containing the labels for the dataset
    """

    n_class_0 = 0
    n_class_1 = 0
    n_class_2 = 0

    

    batches = dataset.take(n_batches).as_numpy_iterator()


    for _, labels in batches:
        n_samp = labels.shape[0]

        for i in range(n_samp):
            classes = np.argmax(labels[i,:,:], axis=1)
            unique_classes, counts = np.unique(classes, return_counts=True)
            for cls, count in zip(unique_classes, counts):
                if cls == 0:
                    n_class_0 += count
                elif cls == 1:
                    n_class_1 += count
                elif cls == 2:
                    n_class_2 += count



    weights =  1 - (np.array([n_class_0, n_class_1, n_class_2]) / np.sum([n_class_0, n_class_1, n_class_2]))

    return weights


# callculate the class weights based on the point counts over the first 100 batches (3200 samples)
class_weights = get_class_weights(augmented_train_ds, 100)

print(class_weights)


# Define the loss function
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

# The less frequent a class, the higher the weight -> the more important in the training process

class_weights = tf.convert_to_tensor(class_weights, dtype=tf.float32)

loss_fn = focal_loss(gamma = 2.0, alpha = class_weights)


# Define the lr_schedule

#lr_schedule = keras.optimizers.schedules.ExponentialDecay(
#    initial_learning_rate=LEARNING_RATE, 
#    decay_steps=100,
#    decay_rate=0.90,
#    staircase=True
#)


# Define early stopping
early_stopping = keras.callbacks.EarlyStopping(
    monitor='val_loss',  # stopps when the val loss rizes
    patience=3, # for 5 epochs
    restore_best_weights=True, # restore the best weights
    verbose=1
)

# define a checkpoint to load the best performing weights
checkpoint_callback = keras.callbacks.ModelCheckpoint(
    filepath='model_checkpoint.h5',  # Path to save the model
    save_best_only=True,  # Save only the best model
    monitor='val_loss',  # Monitor validation loss
    mode='min',  # Save the model with minimum validation loss
    verbose=1
)


# import the model. We use 0.01 l2 and 0.3 drop out
model = get_point_net_small(NUM_POINTS,NUM_CLASSES,0.01,0.3)

## Start model training

pretrained_model, history = experiment_orchestrator(
    epochs=EPOCHS, 
    model=model, 
    loss_fn=loss_fn, 
    lr_schedule= LEARNING_RATE, # we just use the constant learning rate
    early_stopping=early_stopping,
    checkpoint_callback=checkpoint_callback, 
    train_dataset=augmented_train_ds, 
    val_dataset=preprocessed_val_ds
)

## generate Validation plots and export the plots

# Compute confusion matrices for training, validation, and test sets (pretrained model)
cm_train_pretrained = compute_confusion_matrix(pretrained_model, augmented_train_ds.take(50), NUM_CLASSES)
cm_val_pretrained = compute_confusion_matrix(pretrained_model, preprocessed_val_ds.take(50), NUM_CLASSES)
cm_test_pretrained = compute_confusion_matrix(pretrained_model, preprocessed_test_ds.take(50), NUM_CLASSES)

# Plot confusion matrices side by side
confusion_matrices_pretrained = plot_multiple_confusion_matrices(
    [cm_train_pretrained, cm_val_pretrained, cm_test_pretrained],
    titles=["Training Set (Pretrained)", "Validation Set (Pretrained)", "Test Set (Pretrained)"],
    class_names=["Ground Points", "Stemm Points", "Leavy Branches"]
)


# Visualize a random point cloud from the first batch of the test dataset
test_example_pretrained = visualize_random_point_cloud_from_batch(pretrained_model, 1, preprocessed_test_ds)
# Visualize a random point cloud from the training dataset
train_example_pretrained = visualize_random_point_cloud_from_batch(pretrained_model, 1, augmented_train_ds)
# Visualize a random point cloud from the validation dataset
val_example_pretrained = visualize_random_point_cloud_from_batch(pretrained_model, 1, preprocessed_val_ds)

# plot the loss and accuracy on the validation and the training set
fig_loss_and_acc = plot_loss_and_accuracy(history)

# plot the recal and the precission on the validation set
fig_recall_precission = plot_recall_and_precision(history)

# path to the folder where the plots of the pretraining are getting  stored
output_pretrained = "output_pretrained"


# Save loss/accuracy  and  precission/recall plots
fig_loss_and_acc.savefig(
    os.path.join(output_pretrained, "loss_and_accuracy_pretrained.png"),
    dpi=300,
    bbox_inches="tight"
)
fig_recall_precission.savefig(
    os.path.join(output_pretrained, "recall_and_precision_pretrained.png"),
    dpi=300,
    bbox_inches="tight"
)

# Save Confusion matrices for pretrained
confusion_matrices_pretrained.savefig(
    os.path.join(output_pretrained, "confusion_matrices_pretrained.png"),
    dpi=300,
    bbox_inches="tight"
)

# Save Example point‐clouds for visualizations
test_example_pretrained.savefig(
    os.path.join(output_pretrained, "test_example_pretrained.png"),
    dpi=300,
    bbox_inches="tight"
)
train_example_pretrained.savefig(
    os.path.join(output_pretrained, "train_example_pretrained.png"),
    dpi=300,
    bbox_inches="tight"
)

val_example_pretrained.savefig(
    os.path.join(output_pretrained, "val_example_pretrained.png"),
    dpi=300,
    bbox_inches="tight"
)

########################################################################################### FINE TUNING ##################################################################################################

# path to the for instance dataset
path_for_instance = "../FOR_INSTANCE_DATASET"

# Open the data_split_metadata.csv file to load the suggested dev/test split

path_to_split_file = path_for_instance + "/" + "data_split_metadata.txt"
data = np.loadtxt(path_to_split_file, dtype=str, delimiter= ",", skiprows=1)

# Create a list of file paths from the metadata for the dev set
file_paths_dev = []
file_paths_test = []

# for every row in the data
for row in data:
    if row[-1] == "dev": # if the last entry is dev
        file_paths_dev.append(row[0]) # append the internal path to the dev list
    else:
        file_paths_test.append(row[0]) # else append it to the test list

# create the full path for loading in the files into this script
full_file_paths_dev = [path_for_instance + "/" + path for path in file_paths_dev]
full_file_paths_test = [path_for_instance + "/" + path for path in file_paths_test]

# Randomly suffle the paths in the dev set

np.random.shuffle(full_file_paths_dev)

# Manual split
train_files = full_file_paths_dev[:int(0.8 * len(full_file_paths_dev))] # the first 80% go to the train dataset
val_files   = full_file_paths_dev[int(0.8 * len(full_file_paths_dev)):] # the rest of the 20% go to the validation dataset
test_files  = full_file_paths_test

# Create datasets
train_ds = tf.data.Dataset.from_tensor_slices(train_files)
val_ds   = tf.data.Dataset.from_tensor_slices(val_files)
test_ds  = tf.data.Dataset.from_tensor_slices(test_files)

# Apply preprocessing 
train_ds = train_ds.map(load_las_file, num_parallel_calls=AUTOTUNE).shuffle(BUFFER_SIZE_FINE_TUNE)
val_ds   = val_ds.map(load_las_file, num_parallel_calls=AUTOTUNE)
test_ds  = test_ds.map(load_las_file, num_parallel_calls=AUTOTUNE)


# Augmentation function does not need to be redefined since nothing changes in terms of augmentation
# Augment the training dataset
augmented_train_ds = train_ds.map(augmentation_fn, num_parallel_calls=AUTOTUNE)

# Apply the processing function
# this has to be redefined, since the class numbers change
preprocess_fn = lambda point_cloud, class_ids: process_point_cloud_tf(
    point_cloud, class_ids,[1, 4, 5], NUM_POINTS, NUM_CLASSES)


train_ds_mapped = augmented_train_ds.map(preprocess_fn, num_parallel_calls=AUTOTUNE)
val_ds_mapped = val_ds.map(preprocess_fn, num_parallel_calls=AUTOTUNE)
test_ds_mapped = test_ds.map(preprocess_fn, num_parallel_calls=AUTOTUNE)

# Step 3: Rebatch to desired size
train_ds_for_instance = train_ds_mapped.batch(BATCH_SIZE_FINE_TUNE).prefetch(AUTOTUNE)
val_ds_for_instance = val_ds_mapped.batch(BATCH_SIZE_FINE_TUNE).prefetch(AUTOTUNE)
test_ds_for_instance = test_ds_mapped.batch(BATCH_SIZE_FINE_TUNE).prefetch(AUTOTUNE)


# Freeze the layers of the pretrained_model
for layer in pretrained_model.layers[:-N_LAYERS_NOT_FROZEN]:
	layer.trainable = False


#lr_schedule_fine_tune = keras.optimizers.schedules.ExponentialDecay(
#    initial_learning_rate=LEARNING_RATE_FINE_TUNE, 
#    decay_steps=100,
#    decay_rate=0.97,
#    staircase=True
#)

# again eraly stopping and model check points
early_stopping = keras.callbacks.EarlyStopping(
    monitor='val_loss',  
    patience=5,
    restore_best_weights=True,
    verbose=1
)

from keras.callbacks import ModelCheckpoint

checkpoint_callback = ModelCheckpoint(
    'best_weights.h5',       # Path where the best weights will be saved
    monitor='val_loss',  # Monitor the validation accuracy
    save_best_only=True,     # Only save the best weights
    mode='min',              # Save the model when the validation loss is minimal
    verbose=1                # Print a message when saving the model
        )

# for the loss we take categorical cross entropy since there is little imbalance left in the data due undersampling the mayority classes when downsampling
loss_fn = keras.losses.CategoricalCrossentropy(from_logits=False)


fine_tuned_model, history_fine_tune = experiment_orchestrator(
    epochs = EPOCHS_FINE_TUNE,
    model = pretrained_model,
    loss_fn = loss_fn,
    lr_schedule = LEARNING_RATE_FINE_TUNE, # we do also directly use the static learning rate
    early_stopping = early_stopping,
    checkpoint_callback = checkpoint_callback,
    train_dataset = train_ds_for_instance,
    val_dataset = val_ds_for_instance
)


# Evaluation

# Compute confusion matrices for training, validation, and test sets
cm_train_for_instance = compute_confusion_matrix(fine_tuned_model, train_ds_for_instance, NUM_CLASSES)
cm_val_for_instance = compute_confusion_matrix(fine_tuned_model, val_ds_for_instance, NUM_CLASSES)
cm_test_for_instance = compute_confusion_matrix(fine_tuned_model, test_ds_for_instance, NUM_CLASSES)

# Plot confusion matrices side by side
confusion_matrices = plot_multiple_confusion_matrices(
    [cm_train_for_instance, cm_val_for_instance, cm_test_for_instance],
    titles=["Training Set", "Validation Set", "Test Set"],
    class_names=["Ground Points", "Stemm Points", "Leavy Branches"]
)

# Visualize loss and accuracy curves
fig_loss_and_acc = plot_loss_and_accuracy(history_fine_tune)

fig_recall_precission = plot_recall_and_precision(history_fine_tune)

# Visualize a random point cloud from the first batch of the test dataset
test_example = visualize_random_point_cloud_from_batch(fine_tuned_model,1, test_ds_for_instance)
# Visualize a random point cloud from the first batch of the training dataset
train_example = visualize_random_point_cloud_from_batch(fine_tuned_model,1, train_ds_for_instance)
# Visualize a random point cloud from the validation dataset
val_example = visualize_random_point_cloud_from_batch(fine_tuned_model,1, val_ds_for_instance)

# Export visualisations

output_fine_tune = "output_fine_tune"

fig_loss_and_acc.savefig(
    os.path.join(output_fine_tune, "loss_and_accuracy.png"),
    dpi=300,
    bbox_inches="tight"
)
fig_recall_precission.savefig(
    os.path.join(output_fine_tune, "recall_and_precision.png"),
    dpi=300,
    bbox_inches="tight"
)

confusion_matrices.savefig(
    os.path.join(output_fine_tune, "confusion_matrices.png"),
    dpi=300,
    bbox_inches="tight"
)

test_example.savefig(
    os.path.join(output_fine_tune, "test_example.png"),
    dpi=300,
    bbox_inches="tight"
)

train_example.savefig(
    os.path.join(output_fine_tune, "train_example.png"),
    dpi=300,
    bbox_inches="tight"
)

val_example.savefig(
    os.path.join(output_fine_tune, "val_example.png"),
    dpi=300,
    bbox_inches="tight"
)


# Save the model
fine_tuned_model.save(os.path.join(output_fine_tune, "fine_tuned_model.h5"))

