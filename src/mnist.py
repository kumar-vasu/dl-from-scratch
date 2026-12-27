"""Minimal MNIST loader: numpy + standard library only.

Downloads the four IDX files once into <repo>/data/mnist/, then reads them
from disk. Returns examples as columns (Ng notation):
    X: (784, n) float64, raw pixels 0..255 (divide by 255 yourself)
    Y: (10, n) one-hot
"""

import gzip
import urllib.request
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "mnist"
BASE_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}


def _download(fname):
    path = DATA_DIR / fname
    if not path.exists():
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        print(f"downloading {fname} ...")
        urllib.request.urlretrieve(BASE_URL + fname, path)
    return path


def _read_images(path):
    # IDX format: 16-byte header (magic, count, rows, cols), then uint8 pixels
    with gzip.open(path, "rb") as f:
        data = np.frombuffer(f.read(), dtype=np.uint8, offset=16)
    return data.reshape(-1, 28 * 28)


def _read_labels(path):
    # IDX format: 8-byte header (magic, count), then uint8 labels
    with gzip.open(path, "rb") as f:
        return np.frombuffer(f.read(), dtype=np.uint8, offset=8)


def load_mnist(n=None, split="train"):
    """Load the first n MNIST examples (all if n is None).

    Args:
        n: number of examples to return
        split: "train" (60,000) or "test" (10,000)

    Returns:
        X: (784, n) float64, pixels 0..255
        Y: (10, n) one-hot labels
    """
    images = _read_images(_download(FILES[f"{split}_images"]))
    labels = _read_labels(_download(FILES[f"{split}_labels"]))
    if n is not None:
        images, labels = images[:n], labels[:n]

    X = images.T.astype(np.float64)       # (784, n)
    Y = np.eye(10)[labels].T              # (10, n)
    return X, Y
