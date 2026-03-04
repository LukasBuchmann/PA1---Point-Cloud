import os
import numpy as np
import tensorflow as tf
from model import unet_3d
from config import *
from preprocess import DataGenerator
from sklearn.utils.class_weight import compute_class_weight
from preprocess import las_to_voxel_grid

def visualize_prediction(las_path, model, confidence_threshold=0.5):
    """
    Visualisiert Vorhersagen für eine LAS-Datei mit Open3D
    
    Args:
        las_path: Pfad zur LAS-Datei
        model: Trainiertes U-Net Modell
        confidence_threshold: Mindestkonfidenz für Darstellung
    """
    import laspy
    import open3d as o3d
    import numpy as np
    
    # 1. LAS-Daten laden und vorverarbeiten
    las = laspy.read(las_path)
    points = np.vstack((las.x, las.y, las.z)).T
    offset = np.min(points, axis=0)
    
    # 2. Voxelgrid erstellen und vorhersagen
    voxel_grid, _ = las_to_voxel_grid(las_path)
    pred_probs = model.predict(voxel_grid[np.newaxis, ...])[0]  # Shape (64,64,64,num_classes)
    
    # 3. Punkte den Voxeln zuordnen
    normalized_points = points - offset
    voxel_indices = (normalized_points / VOXEL_SIZE).astype(int)
    voxel_indices = np.clip(voxel_indices, 0, GRID_SIZE-1)
    
    # 4. Klassenvorhersagen für jeden Punkt
    point_labels = np.zeros(len(points), dtype=int)
    point_confidences = np.zeros(len(points))
    
    for i, (x,y,z) in enumerate(voxel_indices):
        class_probs = pred_probs[x,y,z]
        pred_class = np.argmax(class_probs)
        confidence = class_probs[pred_class]
        
        if confidence >= confidence_threshold:
            point_labels[i] = pred_class
            point_confidences[i] = confidence
        else:
            point_labels[i] = 0  # Unsichere Vorhersagen als unklassifiziert
    
    # 5. Farben nach Klasse und Konfidenz
    colors = np.array([CLASS_COLORS.get(l, [0.5,0.5,0.5]) for l in point_labels])
    
    # Konfidenz als Helligkeit darstellen
    colors = colors * point_confidences[:, np.newaxis]
    colors = np.clip(colors, 0, 1)
    
    # 6. Open3D Visualisierung
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    
    # Koordinatensystem hinzufügen
    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
        size=1.0, origin=offset)
    
    # Legende erstellen
    legend_geometries = []
    for class_id, color in CLASS_COLORS.items():
        if class_id in np.unique(point_labels):
            sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.2)
            sphere.translate([0, 0, class_id])
            sphere.paint_uniform_color(color)
            legend_geometries.append(sphere)
            
            text = o3d.geometry.Text3D(
                f"{CLASS_NAMES.get(class_id, f'Class {class_id}')}", 
                position=[0.5, 0, class_id],
                font_size=0.3)
            legend_geometries.append(text)
    
    # Visualisierung
    o3d.visualization.draw_geometries(
        [pcd, coord_frame] + legend_geometries,
        window_name=f"LiDAR Segmentation - {os.path.basename(las_path)}",
        width=1200,
        height=800,
        zoom=0.6,
        front=[-0.5, -0.3, 0.8],
        lookat=np.mean(points, axis=0),
        up=[0, 0, 1]
    )

if __name__ == "__main__":
    model = tf.keras.models.load_model('unet3d_lidar_segmentation.h5')
    visualize_prediction('test.las', model, confidence_threshold=0.7)