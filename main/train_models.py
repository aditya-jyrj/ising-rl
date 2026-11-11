import numpy as np
import utils as ut
import time
import os

# Physical parameters
BJ_values = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0]
Balpha = 1.0

# Monte Carlo parameters
sweeps = 20000
n_samples = 100
interval = 50

# training parameters
learning_rate = 0.05
epochs = 5000
lam = 0

n_images = 70000
os.makedirs("models", exist_ok=True)

for BJ in BJ_values:
    data = f"BJ{BJ}_Balpha{Balpha}_{n_images}_{sweeps}_{n_samples}_{interval}.npz"
    print(f"data = {data}\n")

    # check if model already exists
    filename = f"models/{data}"

    if os.path.exists(filename):
        print(f"Skipping BJ={BJ}: model already exists")
        continue

    # load and prepare data
    with np.load(f"datasets/{data}") as dataset:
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

    print("NaN values:", np.isnan(X_train).any())
    print("Infinite values:", np.isinf(X_train).any(), "\n")

    print("Maximum absolute value:", np.max(np.abs(X_train)))
    print("Mean absolute value:", np.mean(np.abs(X_train)), "\n")

    print("Validation NaNs:", np.isnan(X_val).any())
    print("Validation infinities:", np.isinf(X_val).any(), "\n")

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
        filename,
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