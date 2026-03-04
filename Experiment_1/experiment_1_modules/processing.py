import numpy as np
from sklearn.preprocessing import OneHotEncoder
from typing import List, Dict, Tuple, Callable
import laspy

#########################################################################################
def extract_xyz_to_numpy(las_file: laspy.LasData) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extracts XYZ coordinates and classification from a LAS file and converts them to numpy arrays.

    Args:
        las_file (laspy.LasData): The LAS file object.

    Returns:
        tuple: A tuple containing:
            - point_cloud (np.ndarray): Numpy array of shape (N, 3) containing XYZ coordinates.
            - classes (np.ndarray): Numpy array of shape (N,) containing class labels.
    """
    point_cloud = np.vstack((las_file.x, las_file.y, las_file.z)).transpose()
    classes = np.array(las_file.classification)
    return point_cloud, classes

def select_classes(point_cloud: np.ndarray, class_ids: np.ndarray, classes_to_select: List[int]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Selects points from the point cloud based on the provided class IDs.

    Args:
        point_cloud (np.ndarray): Numpy array of shape (N, 3) containing XYZ coordinates.
        class_ids (np.ndarray): Numpy array of shape (N,) containing class labels.
        classes_to_select (list): List of class IDs to select.

    Returns:
        tuple: A tuple containing:
            - point_cloud (np.ndarray): Numpy array of shape (M, 3) containing selected XYZ coordinates.
            - class_ids (np.ndarray): Numpy array of shape (M,) containing selected class labels.
    """
    bool_mask = np.isin(class_ids,classes_to_select)
    class_ids_to_keep = class_ids[bool_mask]
    points_to_keep = point_cloud[bool_mask]
    return  points_to_keep, class_ids_to_keep

def normalize_point_cloud(point_cloud: np.ndarray) -> np.ndarray:
    """
    Normalizes the point cloud by centering it around the origin and scaling it to fit within a unit sphere.

    Args:
        point_cloud (np.ndarray): Numpy array of shape (N, 3) containing XYZ coordinates.

    Returns:
        np.ndarray: Normalized point cloud of shape (N, 3).
    """
    centroid = np.mean(point_cloud, axis=0)
    point_cloud = point_cloud - centroid
    scale = np.max(np.linalg.norm(point_cloud, axis=1))
    point_cloud_norm = point_cloud / scale
    return point_cloud_norm

def get_weights(labels: np.ndarray) -> np.ndarray:
    """
    Computes weights for each class based on their frequency in the dataset.

    Args:
        labels (np.ndarray): Numpy array of shape (N,) containing class labels.

    Returns:
        np.ndarray: Numpy array of shape (N,) containing weights for each class.    
    """
    class_labels, counts = np.unique(labels, return_counts=True)
    class_freq = dict(zip(class_labels, counts))

    # Assign weights: higher frequency → higher sampling probability
    class_weights = np.array([class_freq[c] for c in labels])
    class_weights = class_weights / class_weights.sum()  # Normalize

    return 1 - class_weights

def weighted_random_downsample(point_cloud: np.ndarray, lables: np.ndarray, num_points: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Randomly downsamples the point cloud using class weights to ensure a balanced representation.

    Args:
        point_cloud (np.ndarray): Numpy array of shape (N, 3) containing XYZ coordinates.
        lables (np.ndarray): Numpy array of shape (N,) containing class labels.
        num_points (int): Number of points to downsample to.

    Returns:
        tuple: A tuple containing:
            - point_cloud_down (np.ndarray): Downsampled point cloud of shape (M, 3).
            - classes_down (np.ndarray): Downsampled class labels of shape (M,).
    """
    if num_points is not None and len(point_cloud) > num_points:
        # Get class frequencies
        class_labels, counts = np.unique(lables, return_counts=True)
        freq_dict = dict(zip(class_labels, counts))

        # Inverse frequency → more rare = more weight
        weights = np.array([1 / freq_dict[c] for c in lables])
        weights = weights / weights.sum()  # Normalize to sum to 1

        # Sample using the weights
        indices = np.random.choice(len(point_cloud), num_points, replace=False, p=weights)

        point_cloud_down = point_cloud[indices]
        classes_down = lables[indices]
    else:
        point_cloud_down = point_cloud
        classes_down = lables

    return point_cloud_down, classes_down

def random_downsample(point_cloud: np.ndarray, lables: np.ndarray, num_points: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Randomly downsamples the point cloud to a specified number of points.

    Args:
        point_cloud (np.ndarray): Numpy array of shape (N, 3) containing XYZ coordinates.
        lables (np.ndarray): Numpy array of shape (N,) containing class labels.
        num_points (int): Number of points to downsample to.


    Returns:
        tuple: A tuple containing:
            - point_cloud_down (np.ndarray): Downsampled point cloud of shape (M, 3).
            - classes_down (np.ndarray): Downsampled class labels of shape (M,).
    """
    if num_points is not None and len(point_cloud) > num_points:
        indices = np.random.choice(len(point_cloud), num_points, replace=False)
        point_cloud_down = point_cloud[indices]
        lables_down = lables[indices]
    else:
        point_cloud_down = point_cloud
        lables_down = lables
    
    return point_cloud_down, lables_down

def one_hot_encode(lables: np.ndarray) -> np.ndarray:
    """
    One-hot encodes a numpy array using sklearn's OneHotEncoder.
    
    Args:
        array (np.ndarray): (N,) array of categorical values.
    
    Returns:
        np.ndarray: One-hot encoded array.
    """
    encoder = OneHotEncoder(sparse_output=False)
    return encoder.fit_transform(lables.reshape(-1, 1))

########################################################################################
def process_point_cloud(las_file: laspy.LasData, 
                        classes_to_keep: List[int],
                        downsample_num_points: int,
                        downsample: bool = True, 
                        downsampling_method='weighted_random_downsample'):
    
    """
    Processes a LAS file to extract, normalize, and downsample point cloud data.
    
    Args:
        las_file (laspy.LasData): The LAS file object.
        classes_to_keep (list): List of class IDs to keep.
        downsample_num_points (int): Number of points to downsample to.
        downsample (bool): Flag indicating whether to downsample the point cloud.
        downsampling_method (str): Method for downsampling ('weighted_random_downsample' or 'random_downsample')."""
    
    # Extract XYZ coordinates and class labels from the LAS file
    point_cloud , classes = extract_xyz_to_numpy(las_file)
    # Select classes based on the provided list
    point_cloud,classes = select_classes(point_cloud, classes, classes_to_keep)
    
    # Check if we wanna downsample the point cloud
    if downsample == True:
        # Downsample the point cloud based on the specified method
        if downsampling_method == 'weighted_random_downsample':
            # Randomly downsample the point cloud to the specified number of points
            point_cloud, classes = weighted_random_downsample(point_cloud, classes, downsample_num_points)
        else:
            # Randomly downsample the point cloud to the specified number of points
            point_cloud, classes = random_downsample(point_cloud, classes, downsample_num_points)

    # Normalize the point cloud
    point_cloud = normalize_point_cloud(point_cloud)
    # One-hot encode the class labels
    classes = one_hot_encode(classes)

    # change to float32
    point_cloud = point_cloud.astype(np.float32)
    classes = classes.astype(np.float32)
    return point_cloud, classes

#########################################################################################