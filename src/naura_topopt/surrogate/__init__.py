"""Surrogate model subpackage (lazy torch import)."""
from .dataset import SurrogateDataset, generate_dataset, grouped_split
from .model import MLPEnsemble
from .train import train_surrogate
