
import tensorflow as tf
import numpy as np


# Define the functions for augmenting the point clouds
def random_rotation_tf(point_cloud):
    """Randomly rotate the point cloud around the Z-axis.
    
    Parameters:
        point_cloud: The point cloud to be rotated, shape (N, 3).
    
    Returns:
        rotated_points: The rotated point cloud, shape (N, 3).
    """

    angle = tf.random.uniform([], 0, 2 * 3.1415926, dtype=tf.float32)
    rotation_matrix = tf.stack([
        [tf.cos(angle), -tf.sin(angle), 0],
        [tf.sin(angle),  tf.cos(angle), 0],
        [0, 0, 1]
    ])
    rotated_points = tf.linalg.matvec(rotation_matrix, point_cloud)
    return rotated_points

def random_scaling_tf(point_cloud, scale_range=(0.8, 1.2)):
    """Randomly scale the point cloud.
    
    Parameters:
        point_cloud: The point cloud to be scaled, shape (N, 3).
        scale_range: A tuple (min_scale, max_scale) for the scaling factor.
    
    Returns:
        scaled_points: The scaled point cloud, shape (N, 3). 
        
    """
    scale = tf.random.uniform([], scale_range[0], scale_range[1], dtype=tf.float32)
    scaled_points = point_cloud * scale
    return scaled_points

def random_jitter_tf(point_cloud, sigma, clip):
    # this has to be quite big, since we jitter scaling the point cloud to a range of [0,1]
    """ Randomly jitter the point cloud.
    Parameters:
        point_cloud: The point cloud to be jittered, shape (N, 3).
        sigma: Standard deviation of the Gaussian noise.
        clip: Maximum value for the noise.
    Returns:
    
        jittered_points: The jittered point cloud, shape (N, 3).
    """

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
augmentation_functions = [random_rotation_tf, random_scaling_tf, random_jitter_tf]

# a list of all augmentation functions. Later 
augmentation_functions = [
    random_rotation_tf,
    random_small_rotation_3d,
    random_scaling_tf,
    random_anisotropic_scaling,
    random_jitter_tf,
]

def random_crop_with_labels(point_cloud, labels, crop_size=10.0):
    """
    Randomly crop a square region within the point cloud's bounding box
    and return only the points (and labels) inside.

    Args:
      point_cloud: [N, 3] float32 tensor
      labels:      [N]    int32 tensor
      crop_size:   side length of the square crop

    Returns:
      cropped_pc:  [M, 3] float32, or all points if M == 0
      cropped_lab: [M]    int32
    """
    # 1) Compute the XY bounds of your cloud
    xy = point_cloud[:, :2]             # [N, 2]
    mins = tf.reduce_min(xy, axis=0)    # [2]
    maxs = tf.reduce_max(xy, axis=0)    # [2]

    # 2) Ensure we can place a crop_size box in those bounds
    span = maxs - mins
    usable = tf.maximum(span - crop_size, 0.0)

    # 3) Sample a random lower-left corner within [mins, maxs - crop_size]
    origin = mins + tf.random.uniform([2], 0.0, 1.0) * usable
    x0, y0 = origin[0], origin[1]
    x1, y1 = x0 + crop_size, y0 + crop_size

    # 4) Mask points inside that box
    inside_x = tf.logical_and(xy[:,0] >= x0, xy[:,0] < x1)
    inside_y = tf.logical_and(xy[:,1] >= y0, xy[:,1] < y1)
    mask     = tf.logical_and(inside_x, inside_y)

    # 5) Return masked points & labels
    cropped_pc  = tf.boolean_mask(point_cloud, mask)
    cropped_lab = tf.boolean_mask(labels,    mask)
    return cropped_pc, cropped_lab


# apply all augmentations
def augment_point_cloud(point_cloud, labels, 
                        max_rotation_angle,
                        random_scaling_range,
                        annisotropic_scaling_range,
                        jitter_sigma,
                        jitter_clip):
    """
    Apply a series of augmentations to the point cloud.
    Parameters:
        point_cloud: The point cloud to be augmented, shape (N, 3).
        labels: The labels for the point cloud, shape (N,).
        max_rotation_angle: Maximum rotation angle in radians used in the random rotation along the Z-axis.
        random_scaling_range: A tuple (min_scale, max_scale) for the random scaling factor used in the homogeneous scaling of the point cloud.
        annisotropic_scaling_range: A tuple (min_scale, max_scale) for the random scaling factor used in the anisotropic scaling of the point cloud.
        jitter_sigma: Standard deviation of the Gaussian noise used to jitter the point cloud.
        jitter_clip: Maximum value for the noise used to jitter the point cloud.
    Returns:
        point_cloud: The augmented point cloud, shape (N, 3).
        labels: The labels for the point cloud, shape (N,).

    """
    # Apply random cropping
    # Note: The random_crop_10x10_tf function is designed to crop a 10m x 10m region from a 25m x 25m point cloud.
    #point_cloud, labels = random_crop_with_labels(point_cloud,labels, crop_size=10.0)
    # Apply random rotation
    point_cloud = random_rotation_tf(point_cloud)
    # Apply random scaling
    point_cloud = random_scaling_tf(point_cloud, random_scaling_range)
    # Apply random jitter
    point_cloud = random_jitter_tf(point_cloud, sigma=jitter_sigma, clip=jitter_clip)
    # Apply random small rotation allong all 3 axes
    point_cloud = random_small_rotation_3d(point_cloud, max_angle=max_rotation_angle)
    # Apply random anisotropic scaling
    point_cloud = random_anisotropic_scaling(point_cloud, scale_range=annisotropic_scaling_range)
    # Apply random cropping
    return point_cloud, labels


