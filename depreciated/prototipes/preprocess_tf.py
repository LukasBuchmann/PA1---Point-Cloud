# Import necessary libraries
import laspy
import tensorflow as tf
import numpy as np


################################################################################
# 0) Load LAS file and extract XYZ coordinates
################################################################################
def extract_xyz_to_tensor(las_file: laspy.LasData):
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
    """Wrapper function to call load_las_file_py using tf.py_function."""
    return tf.py_function(
        func=load_las_file_py,  # Python function to call
        inp=[path],  # Input to the function (just the path tensor)
        Tout=(tf.float32, tf.int32)  # Output types: point cloud and label tensors
    )


################################################################################
# 1) Select only certain classes
################################################################################
@tf.function(input_signature=[
    tf.TensorSpec(shape=[None, None, 3], dtype=tf.float32),  # point_cloud shape (batch_size, num_points, 3)
    tf.TensorSpec(shape=[None, None], dtype=tf.int32),       # class_ids shape (batch_size, num_points)
    tf.TensorSpec(shape=[None], dtype=tf.int32)               # classes_to_keep shape (len(classes_to_keep))
])
def select_classes_tf(point_cloud, class_ids, classes_to_keep):
    # Generate a boolean mask for the classes to keep
    mask = tf.reduce_any(
        tf.equal(
            tf.expand_dims(class_ids, -1),  # Shape: (batch_size, num_points, 1)
            tf.expand_dims(classes_to_keep, 0)  # Shape: (1, len(classes_to_keep))
        ),
        axis=-1  # This ensures mask shape becomes (batch_size, num_points)
    )
    
    # Ensure the mask has the correct shape: (batch_size, num_points)
    tf.debugging.assert_shapes([(mask, [None, None])])  # Make sure the mask has shape (batch_size, num_points)
    print(f"Mask shape: {tf.shape(mask)}")
    
    # Apply the mask to the point cloud to select the corresponding points
    # Now, mask has shape (batch_size, num_points)
    pc_sel = tf.boolean_mask(point_cloud, mask)  # Apply mask to point cloud
    cls_sel = tf.boolean_mask(class_ids, mask)  # Apply mask to class ids

    return pc_sel, cls_sel

################################################################################
# 2) Normalize to unit sphere
################################################################################
def normalize_point_cloud_tf(point_cloud: tf.Tensor) -> tf.Tensor:
    """
    Centers at origin and scales so max distance = 1.
      point_cloud: [N,3]
    Returns:
      [N,3] normalized
    """
    centroid = tf.reduce_mean(point_cloud, axis=0, keepdims=True)    # [1,3]
    pc_cent  = point_cloud - centroid                                # [N,3]
    # norms: [N]
    norms    = tf.norm(pc_cent, axis=1)
    scale    = tf.reduce_max(norms)                                   # scalar
    return pc_cent / tf.maximum(scale, 1e-6)

################################################################################
# 3) Random downsampling (uniform)
################################################################################
def random_downsample_tf(point_cloud: tf.Tensor,
                         class_ids: tf.Tensor,
                         num_points: int):
    """
    Uniformly sample without replacement.
    """
    N = tf.shape(point_cloud)[0]
    idx = tf.random.shuffle(tf.range(N))[:num_points]
    return tf.gather(point_cloud, idx), tf.gather(class_ids, idx)

################################################################################
# 4) Weighted random downsampling (inverse-frequency + Gumbel trick)
################################################################################
def weighted_downsample_tf(point_cloud: tf.Tensor,
                           class_ids: tf.Tensor,
                           num_points: int,
                           seed: tf.Tensor = tf.constant([0,0])):
    """
    Uses the Gumbel-max trick to sample without replacement
    according to weights = 1/frequency(class).
    """
    # find frequency per sample
    unique, idx, counts = tf.unique_with_counts(class_ids)
    freq_per_sample     = tf.gather(counts, idx)            # [N]
    weights             = 1.0 / tf.cast(freq_per_sample, tf.float32)
    weights            /= tf.reduce_sum(weights)            # normalize
    
    # Gumbel noise
    u      = tf.random.stateless_uniform(tf.shape(weights), seed=seed, dtype=tf.float32)
    gumbel = -tf.math.log(-tf.math.log(u + 1e-9) + 1e-9)
    
    # scores = log(w) + gumbel → top k
    scores = tf.math.log(weights + 1e-9) + gumbel
    topk   = tf.math.top_k(scores, k=num_points, sorted=False).indices
    
    return tf.gather(point_cloud, topk), tf.gather(class_ids, topk)

################################################################################
# 5) One-hot encoding
################################################################################
def one_hot_encode_tf(class_ids: tf.Tensor,
                      num_classes: int) -> tf.Tensor:
    """
    Args:
      class_ids:   [M] int32 or int64
      num_classes: total distinct classes
    Returns:
      [M, num_classes] float32
    """
    return tf.one_hot(class_ids, depth=num_classes, dtype=tf.float32)

#################################################################################
# 6) Compute class weights
#################################################################################
def compute_class_weights(labels):
    """
    Compute inverse frequency weights for labels.
    Args:
        labels: Tensor of shape (N,) with int class labels.
    Returns:
        weights: Tensor of shape (N,) with sampling weights.
    """
    unique_labels, _, counts = tf.unique_with_counts(labels)
    count_table = tf.lookup.StaticHashTable(
        tf.lookup.KeyValueTensorInitializer(unique_labels, counts), default_value=1
    )
    class_counts = count_table.lookup(labels)
    weights = tf.math.reciprocal(tf.cast(class_counts, tf.float32))
    weights = weights / tf.reduce_sum(weights)
    return weights

#################################################################################
# 7) Weighted random downsampling (TensorFlow-compatible)
#################################################################################
def weighted_random_downsample_tf(point_cloud, labels, num_points):
    """
    TensorFlow-compatible weighted downsampling.
    Args:
        point_cloud: Tensor of shape (N, 3)
        labels: Tensor of shape (N,)
        num_points: scalar int
    Returns:
        point_cloud_down: Tensor of shape (M, 3)
        labels_down: Tensor of shape (M,)
    """
    num_points = tf.minimum(tf.shape(point_cloud)[0], num_points)
    
    weights = compute_class_weights(labels)
    indices = tf.random.categorical(tf.math.log([weights]), num_points)[0]
    
    # Gather downsampled points
    point_cloud_down = tf.gather(point_cloud, indices)
    labels_down = tf.gather(labels, indices)

    return point_cloud_down, labels_down

################################################################################
# Example of chaining them all in a single preprocess function
################################################################################
def preprocess_point_cloud_tf(point_cloud: tf.Tensor,
                               class_ids: tf.Tensor,
                               classes_to_keep: tf.Tensor,
                               num_points: int,
                               num_classes: int) -> tf.Tensor:
    # Use tf.shape to get the runtime shape
    point_cloud_shape = tf.shape(point_cloud)
    class_ids_shape = tf.shape(class_ids)

    print(f"Point cloud shape: {point_cloud_shape}")
    print(f"Classes shape: {class_ids_shape}")

    pc, cls = select_classes_tf(point_cloud, class_ids, classes_to_keep)
    # 2) normalize
    pc = normalize_point_cloud_tf(pc)
    # 3) downsample (choose one)
    pc, cls = weighted_downsample_tf(pc, cls, num_points)
    # 4) one-hot
    cls_ohe = one_hot_encode_tf(cls, num_classes)
    return pc, cls_ohe


if __name__ == "__main__":
    ###
    # Debugging: Check the functions in isolation
    ###
    # Load a LAS file (replace with your own file path)
    # Load either a synthetic dataset or a real dataset
    las_file_path = "prototipes/setup_on_hpc/generated_plots/simulated_plot_2.las"

    # Define parameters (must be the same as in the file these functions get used in)
    classes_to_keep = tf.constant([1, 2, 3])  # Example classes to keep
    num_points = 2000  # Number of points to sample
    num_classes = 3   # Total number of classes

    # Print the shapes of the tensors
    point_cloud, class_ids = load_las_file(las_file_path)
    print(f"Point cloud shape: {point_cloud.shape}")
    print(f"Class IDs shape: {class_ids.shape}")
    print("############################################")

    # Check the select_classes_tf function
    pc, cls = select_classes_tf(point_cloud, class_ids, classes_to_keep)
    print(f"Selected point cloud shape: {pc.shape}")
    print(f"Selected class IDs shape: {cls.shape}")
    print("############################################")

    # Check the weighted_downsample_tf function
    pc, cls = weighted_downsample_tf(pc, cls, num_points)
    print(f"Selected point cloud shape: {pc.shape}")
    print(f"Selected class IDs shape: {cls.shape}")
    print("############################################")

    # Check the one_hot_encode_tf function
    cls_ohe = one_hot_encode_tf(cls, num_classes)
    print(f"Selected class IDs shape: {cls_ohe.shape}")

  