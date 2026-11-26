import time
import numpy as np
from pathlib import Path
from sklearn.datasets import fetch_openml

import utils as ut

# Regularisation parameters
lambdas = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
learning_rate = 0.05
epochs = 5000

# Datasets to test first
dataset_files = sorted(Path("datasets").glob("BJ*_Balpha*.npz"))

# Load MNIST
X_mnist, y_mnist = fetch_openml(
    "mnist_784", version=1,
    return_X_y=True, as_frame=False
)

X_mnist = X_mnist.astype(np.float32) / 255
y_mnist = y_mnist.astype(int)

model_dir = Path("regularised_models")
model_dir.mkdir(exist_ok=True)

for lam in lambdas:
    for dataset_file in dataset_files:

        with np.load(dataset_file) as dataset:
            BJ = float(dataset["BJ"])
            Balpha = float(dataset["Balpha"])
            X_ising = dataset["X"]
            y = dataset["y"]

        assert np.array_equal(y, y_mnist)

        X_combined = np.hstack((X_mnist, X_ising))

        X_train = X_combined[:50000]
        X_val = X_combined[50000:60000]
        y_train = y[:50000]
        y_val = y[50000:60000]

        mean = X_train.mean(axis=0)
        std = X_train.std(axis=0)
        std[std == 0] = 1

        X_train = (X_train - mean) / std
        X_val = (X_val - mean) / std



        model_file = model_dir / f"{dataset_file.stem}_lam{lam:g}.npz"

        if model_file.exists():
            print(f"Skipping {model_file.name}", flush=True)
            continue

        print(f"\nTraining BJ={BJ}, Balpha={Balpha}, lambda={lam}", flush=True)

        start = time.perf_counter()

        W, b, losses = ut.train(
            X_train, y_train,
            learning_rate=learning_rate,
            epochs=epochs,
            lam=lam,
            return_losses=True
        )

        train_accuracy = np.mean(ut.predict(X_train, W, b) == y_train)
        val_accuracy = np.mean(ut.predict(X_val, W, b) == y_val)

        elapsed = time.perf_counter() - start

        if not np.isfinite(losses).all():
            raise ValueError(f"Nonfinite loss for BJ={BJ}, Balpha={Balpha}, lambda={lam}")

        np.savez_compressed(
            model_file,
            W=W, b=b, mean=mean, std=std,
            losses=losses,
            BJ=BJ, Balpha=Balpha,
            lam=lam, learning_rate=learning_rate,
            epochs=epochs,
            train_accuracy=train_accuracy,
            val_accuracy=val_accuracy
        )

        print(f"Train: {train_accuracy:.2%}", flush=True)
        print(f"Validation: {val_accuracy:.2%}", flush=True)
        print(f"Time: {elapsed / 60:.2f} min", flush=True)

print("\nFinished all regularisation experiments.")