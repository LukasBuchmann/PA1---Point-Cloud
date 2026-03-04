import os
import numpy as np

# Pfade
DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')
RAW_DIR = os.path.join(DATA_DIR, 'raw')
PROCESSED_DIR = os.path.join(DATA_DIR, 'processed')

# Deaktivierung oneDNN für deterministische Ergebnisse
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# Voxel-Parameter
VOXEL_SIZE = 0.1  # in Metern
GRID_SIZE = 64    # Voxel pro Dimension

# Training Parameter
BATCH_SIZE = 2
EPOCHS = 100
TEST_SPLIT = 0.15
VAL_SPLIT = 0.15

# Ändern Sie dies:
NUM_FEATURES = 1  # Für binäre Voxel-Besetzung (0 oder 1)

# Stellen Sie sicher, dass CLASSES nur vorhandene Labels enthält
CLASSES = {
    2: "Terrain",
    3: "Out-points", 
    4: "Stem",
    5: "Live-branches",
    6: "Woody-branches"
}

NUM_CLASSES = len(CLASSES)

# Farben für Visualisierung (RGB 0-1)
CLASS_COLORS = {
    0: [0.5, 0.5, 0.5],  # Grau
    2: [0.3, 0.2, 0.1],  # Braun
    3: [0.1, 0.1, 0.1],  # Schwarz
    4: [1.0, 0.0, 0.0],  # Rot
    5: [0.0, 1.0, 0.0],  # Grün
    6: [0.8, 0.5, 0.0]   # Orange
}

# Intensitäts-Normalisierung (aus Datenstatistik)
INTENSITY_MEAN = 150.0  # An Ihre Daten anpassen
INTENSITY_STD = 50.0    # An Ihre Daten anpassen

# Höhennormalisierung (aus Bounding Box)
Z_MIN = 0.0             # Minimaler Höhenwert im Datensatz
Z_MAX = 30.0            # Maximaler Höhenwert im Datensatz

# Modellparameter
INITIAL_FILTERS = 32    # Startfilter für U-Net
DROPOUT_RATE = 0.2      # Regularisierung
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4