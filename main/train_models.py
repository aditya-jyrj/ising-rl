import numpy as np
import utils as ut
import time
from pathlib import Path

dataset_dir = Path("datasets")
model_dir = Path("models")

dataset_files = sorted(dataset_dir.glob("*.npz"))

# training parameters
learning_rate = 0.05
epochs = 5000
lam = 0

for dataset_file in dataset_files:

    # check if model already exists
    model_file = model_dir / dataset_file.name
    if model_file.exists():
        print(f"Skipping {dataset_file.name}: model already exists")
        continue
    print("")

    # load dataset
    with np.load(dataset_file) as dataset:
        X = dataset["X"]
        y = dataset["y"]
        BJ = float(dataset["BJ"])
        Balpha = float(dataset["Balpha"])

    # 50k training, 10k validation and 10k testing
    X_train = X[:50000]
    X_val = X[50000:60000]

    y_train = y[:50000]
    y_val = y[50000:60000]

    # normalise data
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1

    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std

    # check integrity of data
    print(X_train.shape, X_val.shape)
    print(f"beta J = {BJ}")
    print(f"beta alpha = {Balpha}\n")

    print("Training NaNs:", np.isnan(X_train).any())
    print("Training infinities:", np.isinf(X_train).any(), "\n")

    print("Validation NaNs:", np.isnan(X_val).any())
    print("Validation infinities:", np.isinf(X_val).any(), "\n")

    print("Maximum absolute value:", np.max(np.abs(X_train)))
    print("Mean absolute value:", np.mean(np.abs(X_train)), "\n")

    # train model
    start = time.perf_counter()
    W, b, losses = ut.train(X_train, y_train, learning_rate=learning_rate, epochs=epochs, lam=lam, return_losses=True)
    elapsed = time.perf_counter() - start

    print(f"Completed BJ = {BJ}")
    print(f"Time taken: {elapsed / 60:.2f} minutes\n")

    print(f"Initial loss: {losses[0]:.4f}")
    print(f"Final loss: {losses[-1]:.4f}")
    print(f"Mean loss over last 100 epochs: {np.mean(losses[-100:]):.4f}\n")

    # compute accuracy
    train_predictions = ut.predict(X_train, W, b)
    val_predictions = ut.predict(X_val, W, b)

    train_accuracy = np.mean(train_predictions == y_train)
    val_accuracy = np.mean(val_predictions == y_val)

    print(f"Training accuracy: {train_accuracy:.2%}")
    print(f"Validation accuracy: {val_accuracy:.2%}\n")

    val_confusion = np.zeros((10, 10), dtype=int)
    np.add.at(val_confusion, (y_val, val_predictions), 1)

    # save file
    np.savez_compressed(
        model_file,
        W=W,
        b=b,
        mean=mean,
        std=std,
        losses=losses,
        BJ=BJ,
        Balpha=Balpha,
        learning_rate=learning_rate,
        epochs=epochs,
        lam=lam,
        train_accuracy=train_accuracy,
        val_accuracy=val_accuracy,
        val_confusion=val_confusion
    )
    print("")

print("All models complete")