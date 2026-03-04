# Import necessary libraries
import tensorflow as tf
import numpy as np

################################################################################
# 1) Define augmentation functions
################################################################################
# Adding random rotation
def random_rotation_tf(point_cloud):
    angle = tf.random.uniform([], 0, 2 * 3.1415926, dtype=tf.float32)
    rotation_matrix = tf.stack([
        [tf.cos(angle), -tf.sin(angle), 0],
        [tf.sin(angle),  tf.cos(angle), 0],
        [0, 0, 1]
    ])
    rotated_points = tf.linalg.matvec(rotation_matrix, point_cloud)
    return rotated_points

# Adding random scaling
def random_scaling_tf(point_cloud, scale_range=(0.8, 1.2)):
    scale = tf.random.uniform([], scale_range[0], scale_range[1], dtype=tf.float32)
    scaled_points = point_cloud * scale
    return scaled_points

# Adding random jitter
def random_jitter_tf(point_cloud, sigma=0.001, clip=0.002):
    noise = tf.clip_by_value(sigma * tf.random.normal(tf.shape(point_cloud)), -clip, clip)
    jittered_points = point_cloud + noise
    return jittered_points


################################################################################
# 2) Define a function to apply augmentations
################################################################################
# List of augmentation functions we can use.
augmentation_functions = [random_rotation_tf, random_scaling_tf, random_jitter_tf]

# Function to apply augmentations to a point cloud by choosing two random functions
def augment_point_cloud(point_cloud, labels):
    # Get two unique random indices for augmentation functions
    indices = tf.random.shuffle(tf.range(3))[:2]

    def apply_augmentation(idx, pc):
        return tf.switch_case(
            idx,
            branch_fns={
                0: lambda: random_rotation_tf(pc),
                1: lambda: random_scaling_tf(pc),
                2: lambda: random_jitter_tf(pc),
            }
        )

    # Sequentially apply two augmentations
    pc = apply_augmentation(indices[0], point_cloud)
    pc = apply_augmentation(indices[1], pc)

    return pc, labels