import laspy
import tensorflow as tf
import numpy as np
from sklearn.preprocessing import OneHotEncoder


def extract_xyz_to_tensor(las_file):
    """
    Extracts XYZ coordinates and classification from a LAS file and converts them to TensorFlow tensors.

    Args:
        las_file (laspy.LasData): The LAS file object.

    Returns:
        tuple: A tuple containing:
            - point_cloud (tf.Tensor): Tensor of shape (N, 3) containing XYZ coordinates.
            - classes (tf.Tensor): Tensor of shape (N,) containing class labels.
    """
    np_point_cloud = np.vstack((las_file.x, las_file.y, las_file.z)).transpose()
    np_classes = np.array(las_file.classification)

    point_cloud_tf = tf.convert_to_tensor(np_point_cloud, dtype=tf.float32)
    classes_tf = tf.convert_to_tensor(np_classes, dtype=tf.int32)

    # Debugging: print out the shapes of the tensors
    return point_cloud_tf, classes_tf

def load_las_file_py(file_path):

    # Decode the file path from tensor to string and load LAS file
    path_str = file_path.numpy().decode("utf-8")  # Convert tensor to string
    
    las_file = laspy.read(path_str)
    
    # Extract point cloud and classes as tensors
    point_cloud_tensor, classes_tensor = extract_xyz_to_tensor(las_file)
    return point_cloud_tensor, classes_tensor

def load_las_file(path):
    pc, cls = tf.py_function(
        func=load_las_file_py,
        inp=[path],
        Tout=(tf.float32, tf.int32)
    )

    # Set the shapes manually — this is crucial!
    pc.set_shape([None, 3])   # [N, 3] point cloud
    cls.set_shape([None])     # [N] class labels

    return pc, cls


################################################################################
# 1) Select only certain classes
################################################################################
@tf.function(input_signature=[
    tf.TensorSpec(shape=[None, 3], dtype=tf.float32),   # [num_points, 3]
    tf.TensorSpec(shape=[None], dtype=tf.int32),        # [num_points]
    tf.TensorSpec(shape=[None], dtype=tf.int32),        # classes_to_keep
])
def select_classes_tf(point_cloud, class_ids, classes_to_keep):
    # Build mask over points whose label is in classes_to_keep
    mask = tf.reduce_any(
        tf.equal(
            tf.expand_dims(class_ids, -1),            # [N, 1]
            tf.expand_dims(classes_to_keep, 0)        # [1, K]
        ),
        axis=-1                                     # → [N]
    )
    pc_sel  = tf.boolean_mask(point_cloud, mask)    # [M,3]
    cls_sel = tf.boolean_mask(class_ids, mask)      # [M]
    return pc_sel, cls_sel


################################################################################
# 2) Normalize to unit sphere
################################################################################
import tensorflow as tf

def normalize_to_unit_cube(point_cloud, epsilon=1e-6):
    """
    Linearly remap a point cloud so that each coordinate axis
    individually lies in [0,1].

    Args:
      point_cloud:  tf.Tensor of shape [N,3], dtype float32
      epsilon:      small constant to avoid division by zero

    Returns:
      pc_norm:      tf.Tensor of shape [N,3], with values ∈ [0,1]
    """
    # 1) Compute per-axis min and max: both shape [1,3]
    mins = tf.reduce_min(point_cloud, axis=0, keepdims=True)
    maxs = tf.reduce_max(point_cloud, axis=0, keepdims=True)

    # 2) Subtract the minimum so range starts at 0
    shifted = point_cloud - mins

    # 3) Divide by (max-min) so the maximum goes to 1
    ranges = maxs - mins
    pc_norm = shifted / (ranges + epsilon)

    return pc_norm


################################################################################
# 3) Random downsampling (uniform)
################################################################################
def random_downsample_tf(point_cloud, class_ids, num_points):
    """
    Uniformly sample `num_points` points+labels from a single point cloud.

    Args:
      point_cloud:  tf.Tensor [N, D]
      class_ids:    tf.Tensor [N]
      num_points:   int

    Returns:
      down_pc:      tf.Tensor [num_points, D]
      down_labels:  tf.Tensor [num_points]
    """
    # Number of points in the incoming cloud
    N = tf.shape(point_cloud)[0]

    # Randomly shuffle indices and take the first num_points
    idx = tf.random.shuffle(tf.range(N))[:num_points]

    down_pc     = tf.gather(point_cloud, idx)   # [num_points, D]
    down_labels = tf.gather(class_ids,   idx)   # [num_points]

    return down_pc, down_labels
################################################################################
# 4) Weighted random downsampling (inverse-frequency + Gumbel trick)
################################################################################
def compute_class_weights(labels):
    """
    Compute inverse-frequency sampling weights for each element in `labels`,
    without ever using the raw label values as indices.
    """
    # unique_vals: [K], idx: [N], counts: [K]
    unique_vals, idx, counts = tf.unique_with_counts(labels)

    # inverse-frequency for each unique class
    inv_freq = 1.0 / tf.cast(counts, tf.float32)       # [K]
    inv_freq /= tf.reduce_sum(inv_freq)                # normalize to sum=1

    # now idx is already in [0..K-1], so we can directly gather
    weights_per_label = tf.gather(inv_freq, idx)       # [N]
    return weights_per_label

def gumbel_top_k_sample(weights, k):
    """
    Sample k indices without replacement using the Gumbel-Top-k trick.
    
    Args:
        weights: Tensor of shape (N,) representing sampling probabilities (not necessarily normalized).
        k: Number of samples to draw.

    Returns:
        indices: Tensor of shape (k,) with sampled indices.
    """
    # Add small epsilon to avoid log(0)
    eps = 1e-8

    # Normalize weights to probabilities
    weights = weights / tf.reduce_sum(weights)

    # Sample Gumbel noise
    uniform = tf.random.uniform(tf.shape(weights), minval=0, maxval=1)
    gumbel = -tf.math.log(-tf.math.log(uniform + eps) + eps)

    # Compute scores using Gumbel-max trick
    scores = tf.math.log(weights + eps) + gumbel

    # Get top-k indices
    top_k = tf.argsort(scores, direction='DESCENDING')[:k]

    return top_k

def weighted_random_downsample_tf(point_cloud, labels, num_points):
    """
    Weighted downsampling without replacement using Gumbel-Top-k.
    Args:
        point_cloud: Tensor of shape (N, 3)
        labels: Tensor of shape (N,)
        num_points: scalar int
    Returns:
        point_cloud_down: Tensor of shape (M, 3)
        labels_down: Tensor of shape (M,)
    """
    # Ensure we sample no more points than are available
    num_points = tf.minimum(tf.shape(point_cloud)[0], num_points)

    # Compute the class weights
    weights = compute_class_weights(labels)

    # Sample indices without replacement using Gumbel-Top-k
    indices = gumbel_top_k_sample(weights, num_points)

    # Gather the sampled points and labels
    point_cloud_down = tf.gather(point_cloud, indices)
    labels_down = tf.gather(labels, indices)

    return point_cloud_down, labels_down


import laspy
import tensorflow as tf
import numpy as np
from sklearn.preprocessing import OneHotEncoder


def extract_xyz_to_tensor(las_file):
    """
    Extracts XYZ coordinates and classification from a LAS file and converts them to TensorFlow tensors.

    Args:
        las_file (laspy.LasData): The LAS file object.

    Returns:
        tuple: A tuple containing:
            - point_cloud (tf.Tensor): Tensor of shape (N, 3) containing XYZ coordinates.
            - classes (tf.Tensor): Tensor of shape (N,) containing class labels.
    """
    np_point_cloud = np.vstack((las_file.x, las_file.y, las_file.z)).transpose()
    np_classes = np.array(las_file.classification)

    point_cloud_tf = tf.convert_to_tensor(np_point_cloud, dtype=tf.float32)
    classes_tf = tf.convert_to_tensor(np_classes, dtype=tf.int32)

    # Debugging: print out the shapes of the tensors
    return point_cloud_tf, classes_tf

def load_las_file_py(file_path):

    # Decode the file path from tensor to string and load LAS file
    path_str = file_path.numpy().decode("utf-8")  # Convert tensor to string
    
    las_file = laspy.read(path_str)
    
    # Extract point cloud and classes as tensors
    point_cloud_tensor, classes_tensor = extract_xyz_to_tensor(las_file)
    return point_cloud_tensor, classes_tensor

def load_las_file(path):
    pc, cls = tf.py_function(
        func=load_las_file_py,
        inp=[path],
        Tout=(tf.float32, tf.int32)
    )

    # Set the shapes manually — this is crucial!
    pc.set_shape([None, 3])   # [N, 3] point cloud
    cls.set_shape([None])     # [N] class labels

    return pc, cls


################################################################################
# 1) Select only certain classes
################################################################################
@tf.function(input_signature=[
    tf.TensorSpec(shape=[None, 3], dtype=tf.float32),   # [num_points, 3]
    tf.TensorSpec(shape=[None], dtype=tf.int32),        # [num_points]
    tf.TensorSpec(shape=[None], dtype=tf.int32),        # classes_to_keep
])
def select_classes_tf(point_cloud, class_ids, classes_to_keep):
    # Build mask over points whose label is in classes_to_keep
    mask = tf.reduce_any(
        tf.equal(
            tf.expand_dims(class_ids, -1),            # [N, 1]
            tf.expand_dims(classes_to_keep, 0)        # [1, K]
        ),
        axis=-1                                     # → [N]
    )
    pc_sel  = tf.boolean_mask(point_cloud, mask)    # [M,3]
    cls_sel = tf.boolean_mask(class_ids, mask)      # [M]
    return pc_sel, cls_sel


################################################################################
# 2) Normalize to unit sphere
################################################################################
import tensorflow as tf

def normalize_point_cloud_tf(point_cloud):
    """
    Shifts the centroid of a point cloud to (0,0,0) and scales so max distance = 1.
      point_cloud: [N,3]
    Returns:
      [N,3] normalized
    """
    # 1) Compute centroid: a [1,3] tensor
    centroid = tf.reduce_mean(point_cloud, axis=0, keepdims=True)  # [1,3]

    # 2) Desired centroid is (0,0,z_value)
    desired_centroid = tf.constant([0.0, 0.0, 0.0], dtype=point_cloud.dtype)  # (3,)

    # 3) Compute shift vector: (3,) = desired_centroid - current_centroid
    shift_vec = desired_centroid - tf.squeeze(centroid, axis=0)  # (3,)

    # 4) Apply shift: broadcast-add to every point
    shifted_pc = point_cloud + shift_vec  # [N,3]

    # 5) Scale so the farthest point is at distance 1
    norms = tf.norm(shifted_pc, axis=1)  # [N]
    scale = tf.reduce_max(norms)         # scalar
    return shifted_pc / tf.maximum(scale, 1e-6)


################################################################################
# 3) Random downsampling (uniform)
################################################################################
def random_downsample_tf(point_cloud, class_ids, num_points):
    """
    Uniformly sample `num_points` points+labels from a single point cloud.

    Args:
      point_cloud:  tf.Tensor [N, D]
      class_ids:    tf.Tensor [N]
      num_points:   int

    Returns:
      down_pc:      tf.Tensor [num_points, D]
      down_labels:  tf.Tensor [num_points]
    """
    # Number of points in the incoming cloud
    N = tf.shape(point_cloud)[0]

    # Randomly shuffle indices and take the first num_points
    idx = tf.random.shuffle(tf.range(N))[:num_points]

    down_pc     = tf.gather(point_cloud, idx)   # [num_points, D]
    down_labels = tf.gather(class_ids,   idx)   # [num_points]

    return down_pc, down_labels
################################################################################
# 4) Weighted random downsampling (inverse-frequency + Gumbel trick)
################################################################################
def compute_class_weights(labels):
    """
    Compute per-point sampling weights, inverse to class frequency,
    without ever indexing by the raw label values.
    """
    unique_vals, idx, counts = tf.unique_with_counts(labels)
    # counts[k] = number of times unique_vals[k] appears in labels

    inv_freq = 1.0 / tf.cast(counts, tf.float32)     # [K]
    inv_freq /= tf.reduce_sum(inv_freq)              # sum-to-1 normalization

    # idx is in [0..K-1], so this gather is always in-range
    weights_per_label = tf.gather(inv_freq, idx)     # [N]
    return weights_per_label

def gumbel_top_k_sample(weights, k):
    """
    Sample k indices without replacement using the Gumbel-Top-k trick.
    
    Args:
        weights: Tensor of shape (N,) representing sampling probabilities (not necessarily normalized).
        k: Number of samples to draw.

    Returns:
        indices: Tensor of shape (k,) with sampled indices.
    """
    # Add small epsilon to avoid log(0)
    eps = 1e-8

    # Normalize weights to probabilities
    weights = weights / tf.reduce_sum(weights)

    # Sample Gumbel noise
    uniform = tf.random.uniform(tf.shape(weights), minval=0, maxval=1)
    gumbel = -tf.math.log(-tf.math.log(uniform + eps) + eps)

    # Compute scores using Gumbel-max trick
    scores = tf.math.log(weights + eps) + gumbel

    # Get top-k indices
    top_k = tf.argsort(scores, direction='DESCENDING')[:k]

    return top_k

def weighted_random_downsample_tf(point_cloud, labels, num_points):
    """
    Weighted downsampling without replacement using Gumbel-Top-k.
    Args:
        point_cloud: Tensor of shape (N, 3)
        labels: Tensor of shape (N,)
        num_points: scalar int
    Returns:
        point_cloud_down: Tensor of shape (M, 3)
        labels_down: Tensor of shape (M,)
    """
    # Ensure we sample no more points than are available
    num_points = tf.minimum(tf.shape(point_cloud)[0], num_points)

    # Compute the class weights
    weights = compute_class_weights(labels)

    # Sample indices without replacement using Gumbel-Top-k
    indices = gumbel_top_k_sample(weights, num_points)

    # Gather the sampled points and labels
    point_cloud_down = tf.gather(point_cloud, indices)
    labels_down = tf.gather(labels, indices)

    return point_cloud_down, labels_down



################################################################################
# 5) One-hot encoding
################################################################################
def reindex_labels(class_ids):
    """
    Packs arbitrary integer labels in `class_ids` down to a 0..K-1 range.
    """
    # tf.unique returns: unique_vals[K], idx_for_each[N]
    _, idx = tf.unique(class_ids)
    # idx is now in [0..K-1], exactly what you want
    return idx

def one_hot_encode_tf(class_ids,
                        num_classes):
    """ One-hot encode the class ids
    Parameters:
        class_ids: the class ids of the point cloud
        num_classes: the number of classes in the dataset (used for one-hot encoding)"""
    return tf.one_hot(class_ids, depth=num_classes, dtype=tf.float32)


################################################################################
# Example of chaining them all in a single preprocess function
################################################################################
def process_point_cloud_tf(point_cloud,
                               class_ids,
                               classes_to_keep,
                               num_points,
                               num_classes
        ):    
    """ Apply all preprocessing steps to the point cloud
    Parameters:
        point_cloud: the point cloud to preprocess
        class_ids: the class ids of the point cloud
        classes_to_keep: the classes that should be kept when selecting from all available classes
        num_points: the number of points to keep after downsampling
        num_classes: the number of classes in the dataset (used for one-hot encoding)

    
    Returns:
        pc: Tensor of shape (M, 3) after preprocessing"""

    # Use tf.shape to get the runtime shape
    point_cloud_shape = tf.shape(point_cloud)
    class_ids_shape = tf.shape(class_ids)

    print(f"Point cloud shape: {point_cloud_shape}")
    print(f"Classes shape: {class_ids_shape}")


    pc, cls = select_classes_tf(point_cloud, class_ids, classes_to_keep)

    reindexed_classes_tensor = reindex_labels(cls)

    # 2) normalize
    pc = normalize_to_unit_cube(pc)
    # 3) downsample (choose one)
    pc, cls = weighted_random_downsample_tf(pc, reindexed_classes_tensor, num_points)
    # 4) one-hot
    cls_ohe = one_hot_encode_tf(cls, num_classes)
    return pc, cls_ohe
