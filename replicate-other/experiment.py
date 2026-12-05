import gzip
import os
import urllib.request

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# settings
B_HIDDEN = 25
B_EPOCHS = 3

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
MNIST_URL = "https://ossci-datasets.s3.amazonaws.com/mnist/"

torch.set_num_threads(1)


def download(name):
    path = os.path.join(DATA_DIR, name)
    if not os.path.exists(path):
        print("downloading", name)
        urllib.request.urlretrieve(MNIST_URL + name, path)
    return path


def read_images(name):
    with gzip.open(download(name)) as f:
        pixels = np.frombuffer(f.read(), dtype=np.uint8, offset=16)  # skip the 16 byte header
    return torch.tensor(pixels.reshape(-1, 784).astype(np.float32)) / 255


def read_labels(name):
    with gzip.open(download(name)) as f:
        labels = np.frombuffer(f.read(), dtype=np.uint8, offset=8)  # skip the 8 byte header
    return torch.tensor(labels.astype(np.int64))


def load_mnist():
    os.makedirs(DATA_DIR, exist_ok=True)
    train_x = read_images("train-images-idx3-ubyte.gz")
    train_y = read_labels("train-labels-idx1-ubyte.gz")
    test_x = read_images("t10k-images-idx3-ubyte.gz")
    test_y = read_labels("t10k-labels-idx1-ubyte.gz")
    assert len(train_x) == len(train_y) == 60000
    assert len(test_x) == len(test_y) == 10000
    return train_x, train_y, test_x, test_y


# network B: the small MNIST classifier that A will try to copy
class SmallMLP(nn.Module):
    def __init__(self, hidden=B_HIDDEN):
        super().__init__()
        self.fc1 = nn.Linear(784, hidden)
        self.fc2 = nn.Linear(hidden, 10)

    def forward(self, x):
        return self.fc2(F.relu(self.fc1(x)))


def train_b(model, train_x, train_y, epochs=B_EPOCHS):
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    for epoch in range(epochs):
        order = torch.randperm(len(train_x))
        for i in range(0, len(train_x), 64):
            idx = order[i:i + 64]
            loss = F.cross_entropy(model(train_x[idx]), train_y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()


def test_accuracy(model, test_x, test_y):
    with torch.no_grad():
        guesses = model(test_x).argmax(dim=1)
    return (guesses == test_y).float().mean().item()


if __name__ == "__main__":
    train_x, train_y, test_x, test_y = load_mnist()
    torch.manual_seed(0)
    b = SmallMLP()
    print("B parameters:", sum(p.numel() for p in b.parameters()))
    train_b(b, train_x, train_y)
    print("B test accuracy:", test_accuracy(b, test_x, test_y))
