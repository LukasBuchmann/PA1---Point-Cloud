import itertools
import os
from typing import List, Dict, Tuple, Callable
import numpy as np
import laspy
### Optuna jupyter notebook direkt übernehmen


# Load a single LAS file
def load_las_file(file_path):
    """Load a LAS file and return the laspy object.
    
    Args:
        file_path (str): Path to the LAS file.
    Returns:
        laspy.LasData: Loaded LAS file as a laspy object.
    """
    las_file = laspy.read(file_path)
    return las_file


