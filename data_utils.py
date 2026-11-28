"""Data loading and splitting for Exercise Sheet 04. You do not need to edit this file.

penguins.csv contains 342 penguins of three species from the Palmer Archipelago, Antarctica
(Gorman, Williams and Fraser, 2014; palmerpenguins R package, CC0).
"""
import os

import numpy as np
import pandas as pd

DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "penguins.csv")
SPECIES = ["Adelie", "Chinstrap", "Gentoo"]  # class c = 0, 1, 2


def load_penguins():
    """Returns the features as a pandas DataFrame of shape (N, D) (one column per feature) and the species y as a
    np.ndarray of shape (N,) with the class labels 0, 1, 2 (see SPECIES)."""
    data = pd.read_csv(DATA_FILE)

    y = data["species"].map({name: c for c, name in enumerate(SPECIES)}).to_numpy()

    return data.drop(columns="species"), y


def train_test_split(x, y, n_train, rng):
    """Randomly splits (x, y) into n_train training examples and the remaining test examples."""
    permutation = rng.permutation(len(y))
    train, test = permutation[:n_train], permutation[n_train:]

    return x[train], x[test], y[train], y[test]
