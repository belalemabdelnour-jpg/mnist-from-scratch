import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def load_data(filepath="train.csv"):
    df = pd.read_csv(filepath)
    data = np.array(df)
    
    np.random.seed(42)
    np.random.shuffle(data)

    dev_data = data[:1000].T
    Y_dev = dev_data[0].astype(int)
    X_dev = dev_data[1:] / 255.0

    train_data = data[1000:].T
    Y_train = train_data[0].astype(int)
    X_train = train_data[1:] / 255.0

    return X_train, Y_train, X_dev, Y_dev

def init_params():
    W1 = np.random.rand(10, 784) - 0.5
    b1 = np.random.rand(10, 1) - 0.5
    W2 = np.random.rand(10, 10) - 0.5
    b2 = np.random.rand(10, 1) - 0.5
    return W1, b1, W2, b2

def relu(Z):
    return np.maximum(Z, 0)

def relu_deriv(Z):
    return Z > 0

def softmax(Z):
    exp_Z = np.exp(Z - np.max(Z, axis=0, keepdims=True))
    return exp_Z / np.sum(exp_Z, axis=0, keepdims=True)

def forward_prop(W1, b1, W2, b2, X):
    Z1 = W1.dot(X) + b1
    A1 = relu(Z1)
    Z2 = W2.dot(A1) + b2
    A2 = softmax(Z2)
    return Z1, A1, Z2, A2

def one_hot(Y):
    one_hot_Y = np.zeros((Y.size, 10))
    one_hot_Y[np.arange(Y.size), Y] = 1
    return one_hot_Y.T

def backward_prop(Z1, A1, Z2, A2, W1, W2, X, Y):
    m = X.shape[1]
    one_hot_Y = one_hot(Y)

    dZ2 = A2 - one_hot_Y
    dW2 = (1 / m) * dZ2.dot(A1.T)
    db2 = (1 / m) * np.sum(dZ2, axis=1, keepdims=True)

    dZ1 = W2.T.dot(dZ2) * relu_deriv(Z1)
    dW1 = (1 / m) * dZ1.dot(X.T)
    db1 = (1 / m) * np.sum(dZ1, axis=1, keepdims=True)

    return dW1, db1, dW2, db2

def update_params(W1, b1, W2, b2, dW1, db1, dW2, db2, lr):
    W1 = W1 - lr * dW1
    b1 = b1 - lr * db1
    W2 = W2 - lr * dW2
    b2 = b2 - lr * db2
    return W1, b1, W2, b2

def get_predictions(A2):
    return np.argmax(A2, axis=0)

def get_accuracy(predictions, Y):
    return np.sum(predictions == Y) / Y.size

def gradient_descent(X, Y, lr=0.1, iterations=500):
    W1, b1, W2, b2 = init_params()

    for i in range(iterations):
        Z1, A1, Z2, A2 = forward_prop(W1, b1, W2, b2, X)
        dW1, db1, dW2, db2 = backward_prop(Z1, A1, Z2, A2, W1, W2, X, Y)
        W1, b1, W2, b2 = update_params(W1, b1, W2, b2, dW1, db1, dW2, db2, lr)

        if i % 50 == 0 or i == iterations - 1:
            preds = get_predictions(A2)
            acc = get_accuracy(preds, Y)
            print(f"Iteration {i:3d} | Accuracy: {acc * 100:.2f}%")

    return W1, b1, W2, b2

def make_predictions(X, W1, b1, W2, b2):
    _, _, _, A2 = forward_prop(W1, b1, W2, b2, X)
    return get_predictions(A2)

if __name__ == "__main__":
    print("Loading data...")
    X_train, Y_train, X_dev, Y_dev = load_data()

    print("Training neural network...")
    W1, b1, W2, b2 = gradient_descent(X_train, Y_train, lr=0.10, iterations=500)

    dev_preds = make_predictions(X_dev, W1, b1, W2, b2)
    dev_acc = get_accuracy(dev_preds, Y_dev)
    print(f"\nFinal Dev Accuracy: {dev_acc * 100:.2f}%\n")

    np.savez("mnist_weights.npz", W1=W1, b1=b1, W2=W2, b2=b2)
    print("Saved weights to mnist_weights.npz")
