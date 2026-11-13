import pandas as pd
import tensorflow as tf
import numpy as np

from pathlib import Path
from sklearn.metrics import mean_absolute_error
from tf.keras import layers

DATA_FILE = Path("data/processed/")