
import os
import gzip
import urllib.request
import numpy as np

from neural_network import NeuralNetwork

# Configuration
BASE_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
DATA_DIR = "data"
MODEL_DIR = "models"

BATCH_SIZE = 128
EPOCHS = 5
LEARNING_RATE = 0.1

FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz"
}


def download_mnist():
    os.makedirs(DATA_DIR, exist_ok=True)

    for filename in FILES.values():
        path = os.path.join(DATA_DIR, filename)

        if not os.path.exists(path):
            print(f"Downloading {filename}...")
            urllib.request.urlretrieve(BASE_URL + filename, path)
        else:
            print(f"Already downloaded: {filename}")


def load_images(filename):
    path = os.path.join(DATA_DIR, filename)

    with gzip.open(path, "rb") as f:
        data = f.read()

    images = np.frombuffer(data, dtype=np.uint8, offset=16)
    images = images.reshape(-1, 784)

    return images.astype(np.float32) / 255.0


def load_labels(filename):
    path = os.path.join(DATA_DIR, filename)

    with gzip.open(path, "rb") as f:
        data = f.read()

    return np.frombuffer(data, dtype=np.uint8, offset=8).copy()


def main():
    print("=" * 50)
    print("NEURAL NETWORK - MNIST TRAINING")
    print("=" * 50)

    # Download dataset
    download_mnist()

    # Load dataset
    print("\nLoading MNIST dataset...")

    X_train = load_images(FILES["train_images"])
    y_train = load_labels(FILES["train_labels"])

    X_test = load_images(FILES["test_images"])
    y_test = load_labels(FILES["test_labels"])

    print("Training images:", X_train.shape)
    print("Testing images:", X_test.shape)

    # Initialize neural network
    model = NeuralNetwork(
        input_size=784,
        hidden_size=128,
        output_size=10
    )

    # Training loop
    print("\nStarting training...\n")

    for epoch in range(EPOCHS):
        indices = np.random.permutation(len(X_train))

        X_shuffled = X_train[indices]
        y_shuffled = y_train[indices]

        total_loss = 0

        for start in range(0, len(X_train), BATCH_SIZE):
            end = start + BATCH_SIZE

            X_batch = X_shuffled[start:end]
            y_batch = y_shuffled[start:end]

            predictions = model.forward(X_batch)

            loss = model.compute_loss(predictions, y_batch)
            total_loss += loss * len(X_batch)

            model.backward(
                X_batch,
                y_batch,
                learning_rate=LEARNING_RATE
            )

        average_loss = total_loss / len(X_train)
        accuracy = model.accuracy(X_test, y_test)

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Loss: {average_loss:.4f} | "
            f"Test Accuracy: {accuracy * 100:.2f}%"
        )

    # Save trained model
    os.makedirs(MODEL_DIR, exist_ok=True)

    model_path = os.path.join(MODEL_DIR, "mnist_model.npz")
    model.save(model_path)

    print("\nTraining completed!")
    print("Model saved at:", model_path)

    # Final evaluation
    final_accuracy = model.accuracy(X_test, y_test)

    print(
        f"Final Test Accuracy: "
        f"{final_accuracy * 100:.2f}%"
    )


if __name__ == "__main__":
    main()
