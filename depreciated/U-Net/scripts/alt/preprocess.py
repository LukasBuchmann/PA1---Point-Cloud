# preprocess.py
import os
import numpy as np
import laspy
import tensorflow as tf
from sklearn.model_selection import train_test_split
from config import *

def las_to_voxel_grid(las_path):
    las = laspy.read(las_path)
    points = np.vstack((las.x, las.y, las.z)).T
    labels = las.classification

    # 1. Normalisierung: Skalierung auf [0, GRID_SIZE]
    min_coords = np.min(points, axis=0)
    points_normalized = points - min_coords  # Auf Ursprung verschieben
    max_coords = np.max(points_normalized, axis=0)
    scale_factor = (GRID_SIZE - 1) / np.max(max_coords)  # -1 um 0-basierte Indizes zu erhalten
    points_scaled = points_normalized * scale_factor

    # 2. Voxel-Indizes berechnen
    voxel_indices = np.floor(points_scaled).astype(int)

    # 3. Grids initialisieren (Jetzt passen alle Punkte!)
    voxel_grid = np.zeros((GRID_SIZE, GRID_SIZE, GRID_SIZE, 1), dtype=np.float32)
    label_grid = np.zeros((GRID_SIZE, GRID_SIZE, GRID_SIZE, len(CLASSES)), dtype=np.float32)

    # 4. Alle Punkte verarbeiten (kein Abschneiden mehr)
    for (vx, vy, vz), label in zip(voxel_indices, labels):
        voxel_grid[vx, vy, vz, 0] = 1
        label_grid[vx, vy, vz, label] = 1

    # 5. Label-Statistik inkl. fehlender Klassen
    unique_labels = np.arange(len(CLASSES))  # Alle möglichen Klassen
    counts = np.bincount(labels, minlength=len(CLASSES))
    print(f"Label-Verteilung: {dict(zip(unique_labels, counts))}")

    # # Ausgeben der unique Labels und der Counts
    # for label in unique_labels:
    #     print(f"Label {label}: {counts[label]} Vorkommen")

    # # 6. Visualisierung des voxel grids mit unterschiedlichen Farben für unterschiedliche Klassen mit open3d
    # import open3d as o3d
    # pcd = o3d.geometry.PointCloud()
    # pcd.points = o3d.utility.Vector3dVector(points_scaled)
    # colors = np.zeros((len(points), 3))  # RGB Farben für jeden Punkt
    # for i, label in enumerate(labels):
    #     if label in CLASSES:
    #         colors[i] = np.array([label / len(CLASSES), 0, 1 - label / len(CLASSES)])
    # pcd.colors = o3d.utility.Vector3dVector(colors)
    # o3d.visualization.draw_geometries([pcd])

    return voxel_grid, label_grid

def prepare_datasets():
    # Alle LAS-Dateien im raw-Ordner finden
    all_files = [os.path.join(RAW_DIR, f) for f in os.listdir(RAW_DIR) if f.endswith('.las')]
    
    # Manuelle Aufteilung (z.B. 70% Train, 15% Val, 15% Test)
    train_files, test_files = train_test_split(all_files, test_size=TEST_SPLIT)
    train_files, val_files = train_test_split(train_files, test_size=VAL_SPLIT/(1-TEST_SPLIT))

    # # Visualisieren der einzelnen files mit open3d
    # import open3d as o3d
    # for file in train_files + val_files + test_files:
    #     las = laspy.read(file)
    #     points = np.vstack((las.x, las.y, las.z)).T
    #     pcd = o3d.geometry.PointCloud()
    #     pcd.points = o3d.utility.Vector3dVector(points)
    #     o3d.visualization.draw_geometries([pcd])
    
    # Verzeichnisse erstellen
    os.makedirs(os.path.join(PROCESSED_DIR, 'train'), exist_ok=True)
    os.makedirs(os.path.join(PROCESSED_DIR, 'val'), exist_ok=True)
    os.makedirs(os.path.join(PROCESSED_DIR, 'test'), exist_ok=True)
    
    # Voxel-Grids speichern
    for split, files in [('train', train_files), ('val', val_files), ('test', test_files)]:
        for file in files:
            voxel, labels = las_to_voxel_grid(file)
            base_name = os.path.basename(file).replace('.las', '.npz')
            np.savez(os.path.join(PROCESSED_DIR, split, base_name), voxel=voxel, labels=labels)
    
    return train_files, val_files, test_files

if __name__ == '__main__':
    train_files, val_files, test_files = prepare_datasets()
    print(f"Train: {len(train_files)} Dateien | Val: {len(val_files)} | Test: {len(test_files)}")


# In preprocess.py
class DataGenerator(tf.keras.utils.Sequence):
    def __init__(self, split='train', **kwargs):  # WICHTIG: kwargs hinzufügen
        super().__init__(**kwargs)  # WICHTIG: Superklasse initialisieren
        self.split = split
        self.file_paths = [
            os.path.join(PROCESSED_DIR, split, f) 
            for f in os.listdir(os.path.join(PROCESSED_DIR, split))
            if f.endswith('.npz')
        ]
        self.on_epoch_end()
    
    def __len__(self):
        return int(np.ceil(len(self.file_paths) / BATCH_SIZE))
    
    def __getitem__(self, idx):
        batch_files = self.file_paths[idx*BATCH_SIZE:(idx+1)*BATCH_SIZE]
        
        X_batch = []
        y_batch = []
        
        for file in batch_files:
            with np.load(file) as data:
                X_batch.append(data['voxel'])
                y_batch.append(data['labels'])

        # Ensure labels are in CLASSES
        y_batch = np.clip(y_batch, min(CLASSES), max(CLASSES))
        
        return (
            np.array(X_batch, dtype=np.float32), 
            np.array(y_batch, dtype=np.float32)
        )

    
    def on_epoch_end(self):
        np.random.shuffle(self.file_paths)

    def _preload_labels(self):
        all_labels = []
        for las_path in self.file_paths:
            _, labels = las_to_voxel_grid(las_path)
            all_labels.extend(labels.flatten())
        return np.array(all_labels)
    
    def get_all_labels(self):
        # Dynamische Extraktion aus allen Batches
        all_labels = []
        for i in range(len(self)):
            _, y = self[i]
            all_labels.append(np.argmax(y, axis=-1).flatten())
        return np.concatenate(all_labels)