import numpy as np


class NeuralNetwork:
    def __init__(self, input_size=784, hidden_size=128, output_size=10):
        self.W1 = np.random.randn(input_size, hidden_size) * np.sqrt(2 / input_size)
        self.b1 = np.zeros((1, hidden_size))

        self.W2 = np.random.randn(hidden_size, output_size) * np.sqrt(2 / hidden_size)
        self.b2 = np.zeros((1, output_size))

    def relu(self, z):
        return np.maximum(0, z)

    def relu_derivative(self, z):
        return (z > 0).astype(float)

    def softmax(self, z):
        exp_values = np.exp(z - np.max(z, axis=1, keepdims=True))
        return exp_values / np.sum(exp_values, axis=1, keepdims=True)

    def forward(self, X):
        self.Z1 = np.dot(X, self.W1) + self.b1
        self.A1 = self.relu(self.Z1)

        self.Z2 = np.dot(self.A1, self.W2) + self.b2
        self.A2 = self.softmax(self.Z2)

        return self.A2

    def compute_loss(self, predictions, y):
        samples = len(y)
        predictions = np.clip(predictions, 1e-12, 1 - 1e-12)

        correct_predictions = predictions[np.arange(samples), y]
        return -np.mean(np.log(correct_predictions))

    def backward(self, X, y, learning_rate=0.01):
        samples = X.shape[0]

        dZ2 = self.A2.copy()
        dZ2[np.arange(samples), y] -= 1
        dZ2 /= samples

        dW2 = np.dot(self.A1.T, dZ2)
        db2 = np.sum(dZ2, axis=0, keepdims=True)

        dA1 = np.dot(dZ2, self.W2.T)
        dZ1 = dA1 * self.relu_derivative(self.Z1)

        dW1 = np.dot(X.T, dZ1)
        db1 = np.sum(dZ1, axis=0, keepdims=True)

        self.W2 -= learning_rate * dW2
        self.b2 -= learning_rate * db2

        self.W1 -= learning_rate * dW1
        self.b1 -= learning_rate * db1

    def predict(self, X):
        probabilities = self.forward(X)
        return np.argmax(probabilities, axis=1)

    def accuracy(self, X, y):
        predictions = self.predict(X)
        return np.mean(predictions == y)

    def save(self, filepath):
        np.savez(
            filepath,
            W1=self.W1,
            b1=self.b1,
            W2=self.W2,
            b2=self.b2
        )

    def load(self, filepath):
        data = np.load(filepath)

        self.W1 = data["W1"]
        self.b1 = data["b1"]
        self.W2 = data["W2"]
        self.b2 = data["b2"]

if __name__ == "__main__":
    model = NeuralNetwork()

    X = np.random.rand(5, 784)
    y = np.array([0, 1, 2, 3, 4])

    predictions = model.forward(X)

    print("Output shape:", predictions.shape)
    print("Predicted digits:", model.predict(X))
    print("Initial loss:", model.compute_loss(predictions, y))

    model.backward(X, y)

    print("Training step completed!")

