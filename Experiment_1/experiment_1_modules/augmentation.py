import tensorflow as tf
import numpy as np
import random 

#########################################################################################
# Define the functions for generating the datasets and train test split
def generate_keras_dataset(point_clouds, lables, BATCH_SIZE_INPUT, is_training = False):
    """
    Generates a TensorFlow dataset from point clouds and labels.
    
    Args:
        point_clouds (numpy.ndarray): Array of point clouds.
        lables (numpy.ndarray): Array of labels corresponding to the point clouds.
        BATCH_SIZE_INPUT (int): Batch size for the dataset.
        is_training (bool): Flag indicating whether the dataset is for training or not.

    Returns:
        tf.data.Dataset: A TensorFlow dataset containing the point clouds and labels.
    """
    dataset = tf.data.Dataset.from_tensor_slices((point_clouds,lables))
    dataset = dataset.shuffle(BATCH_SIZE_INPUT) if is_training else dataset
    dataset = dataset.batch(batch_size=BATCH_SIZE_INPUT)
    return dataset

def train_test_split(features, lables, test_train_split, val_train_split, BATCH_SIZE_INPUT):
    N = len(features)

    split_index_test_train = int(np.ceil(test_train_split * N)) 
    train_dataset = generate_keras_dataset(features[split_index_test_train:],lables[split_index_test_train:], BATCH_SIZE_INPUT, is_training=True)
    test_dataset = generate_keras_dataset(features[:split_index_test_train], lables[:split_index_test_train], BATCH_SIZE_INPUT, is_training=False)

    M = len(train_dataset)
    split_index_val_train = int(np.ceil(val_train_split * M))

    val_dataset = train_dataset.take(split_index_val_train)
    train_dataset = train_dataset.skip(split_index_val_train)

    return train_dataset, val_dataset, test_dataset

#########################################################################################
# Define the functions for augmenting the point clouds
def random_rotation_tf(point_cloud):
    angle = tf.random.uniform([], 0, 2 * 3.1415926, dtype=tf.float32)
    rotation_matrix = tf.stack([
        [tf.cos(angle), -tf.sin(angle), 0],
        [tf.sin(angle),  tf.cos(angle), 0],
        [0, 0, 1]
    ])
    rotated_points = tf.linalg.matvec(rotation_matrix, point_cloud)
    return rotated_points

def random_scaling_tf(point_cloud, scale_range=(0.8, 1.2)):
    scale = tf.random.uniform([], scale_range[0], scale_range[1], dtype=tf.float32)
    scaled_points = point_cloud * scale
    return scaled_points

def random_jitter_tf(point_cloud, sigma=0.001, clip=0.002):
    noise = tf.clip_by_value(sigma * tf.random.normal(tf.shape(point_cloud)), -clip, clip)
    jittered_points = point_cloud + noise
    return jittered_points


def random_small_rotation_3d(point_cloud, max_angle):
    """ Randomly rotate the point cloud in 3D space.
    Parameters:
        point_cloud: The point cloud to be rotated, shape (N, 3).
        max_angle: Maximum rotation angle in radians.
    
    Returns:
        rotated_points: The rotated point cloud, shape (N, 3).
    """
    # generate 3 random angles for rotation around x, y, z axes
    angles = tf.random.uniform([3], -max_angle, max_angle)

    ## create rotation matrices for each axis using one angle each

    # Rotation around x-axis
    Rx = tf.stack([[1, 0, 0],
                   [0, tf.cos(angles[0]), -tf.sin(angles[0])],
                   [0, tf.sin(angles[0]), tf.cos(angles[0])]])
    
    # Rotation around y-axis
    Ry = tf.stack([[tf.cos(angles[1]), 0, tf.sin(angles[1])],
                   [0, 1, 0],
                   [-tf.sin(angles[1]), 0, tf.cos(angles[1])]])
    # Rotation around z-axis
    Rz = tf.stack([[tf.cos(angles[2]), -tf.sin(angles[2]), 0],
                   [tf.sin(angles[2]), tf.cos(angles[2]), 0],
                   [0, 0, 1]])
    # Combine the rotation matrices by matrix multiplication
    R = tf.matmul(tf.matmul(Rz, Ry), Rx)

    # Apply the composite rotation matrix to the point cloud
    return tf.linalg.matvec(R, point_cloud)

def random_anisotropic_scaling(point_cloud, scale_range=(0.6, 1.4)):
    """Randomly scale the point cloud anisotropically.
    
    Parameters:
        point_cloud: The point cloud to be scaled, shape (N, 3).
        scale_range: A tuple (min_scale, max_scale) for the scaling factors.
    
    Returns:
        scaled_points: The scaled point cloud, shape (N, 3).
    """
    # Randomly scale the point cloud anisotropically.
    scales = tf.random.uniform([3], scale_range[0], scale_range[1])

    return point_cloud * scales

# List of augmentation functions we can use.
augmentation_functions = [random_rotation_tf, random_scaling_tf, random_jitter_tf, random_small_rotation_3d, random_anisotropic_scaling]

#########################################################################################
def generate_train_test_split(
                        features,
                        labels,
                        test_train_split,
                        val_train_split, 
                        BATCH_SIZE_INPUT):
    """
    Given a set of point clouds and labels, generate a train/test split.
    The train set is further split into a training and validation set.

    Args:
        features (numpy.ndarray): Array of point clouds.
        labels (numpy.ndarray): Array of labels corresponding to the point clouds.
        test_train_split (float): Proportion of data to use for the test set.
        val_train_split (float): Proportion of training data to use for the validation set.

    Returns:
        train_dataset (tf.data.Dataset): Training dataset.
        val_dataset (tf.data.Dataset): Validation dataset.
        test_dataset (tf.data.Dataset): Test dataset.
    """  
    # Generate the dataset with the point clouds and labels
    train_dataset, val_dataset, test_dataset = train_test_split(features,
                                                                labels, 
                                                                test_train_split,
                                                                val_train_split,
                                                                BATCH_SIZE_INPUT)
    
    return train_dataset, val_dataset, test_dataset


def generate_augmented_dataset(original_dataset, 
                               num_augmented):
    """
    Given an original tf.data.Dataset (with tuples of (point_cloud, label)),
    generate a new tf.data.Dataset that is the concatenation of `num_augmented`
    augmented datasets. For each augmented dataset, two distinct augmentation
    functions (randomly chosen) are applied in sequence to the point cloud.
    
    Args:
      original_dataset: a tf.data.Dataset where each element is a tuple (x, y)
         with x: point_cloud tensor and y: label.
      num_augmented: number of augmented datasets to generate.
      
    Returns:
      A tf.data.Dataset containing all the augmented data.
    """
    augmented_datasets = []

    for i in range(num_augmented):
        # Randomly choose 2 distinct augmentation functions.
        funcs = random.sample(augmentation_functions, 2)
        
        # Compose them into one function:
        # First apply funcs[0] then funcs[1].
        def composed_augmentation(x):
            x = random_rotation_tf(x)
            x = random_scaling_tf(x)
            x = random_jitter_tf(x)
            x = random_small_rotation_3d(x, max_angle=0.1)
            x = random_anisotropic_scaling(x, scale_range=(0.6, 1.4))
            return x
        
        # Map the composed augmentation over the original dataset.
        ds_aug = original_dataset.map(lambda x, y: (composed_augmentation(x), y))
        augmented_datasets.append(ds_aug)
        
    # Concatenate all augmented datasets into one final dataset.
    final_augmented_dataset = augmented_datasets[0]
    for ds in augmented_datasets[1:]:
        final_augmented_dataset = final_augmented_dataset.concatenate(ds)
    
    return final_augmented_dataset

#########################################################################################

def augment_point_cloud(point_cloud, augmentation_functions):
    """
    Apply two randomly chosen (distinct) augmentation functions in sequence
    to a single point cloud tensor.
    
    Args:
        point_cloud: A Tensor representing a point cloud (e.g., [N_points, 3]).
        augmentation_functions: A list of augmentation functions to choose from.
        
    Returns:
        Augmented point cloud tensor.
    """
    funcs = random.sample(augmentation_functions, 2)
    augmented = funcs[1](funcs[0](point_cloud))
    return augmented


def random_crop_10x10_tf(point_cloud, crop_size=10.0, full_size=25.0):
    """
    Randomly crops a 10m x 10m region from a 25m x 25m point cloud.
    
    Args:
        point_cloud: Tensor of shape [N, 3], where N is the number of points, and
                     each point has (x, y, z) coordinates.
        crop_size: Size of the square crop (default 10.0 meters).
        full_size: Size of the full plot (default 25.0 meters).
        
    Returns:
        Cropped point cloud as a Tensor of shape [M, 3], where M <= N depending on how many
        points fall within the crop window.
    """
    # Sample a random origin (x, y) for the 10x10 crop within the 25x25 range
    max_start = full_size - crop_size
    x_start = tf.random.uniform([], 0, max_start, dtype=tf.float32)
    y_start = tf.random.uniform([], 0, max_start, dtype=tf.float32)

    x_end = x_start + crop_size
    y_end = y_start + crop_size

    # Get mask of points within the cropped box
    x, y, z = tf.split(point_cloud, num_or_size_splits=3, axis=1)
    mask_x = tf.logical_and(x >= x_start, x < x_end)
    mask_y = tf.logical_and(y >= y_start, y < y_end)
    mask = tf.logical_and(mask_x, mask_y)
    mask = tf.reshape(mask, [-1])  # flatten for boolean indexing

    cropped_points = tf.boolean_mask(point_cloud, mask)

    return cropped_points

