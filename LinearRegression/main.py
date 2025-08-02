import numpy as np

class LinearRegression:
    def __init__(self, lr=0.01):
        self.weights = None
        self.bias = 0
        self.lr = lr

    def predict(self, X):
        return np.dot(X, self.weights) + self.bias

    def train(self, X, y, training_steps):
        mse_losses = []
        if self.weights is None:
            self.weights = np.random.randn(X.shape[1])
        for i in range(training_steps):

            self.update_weights(X, y)
            mse_loss = self.compute_mse_loss(X, y)
            if i%10 == 0:
                print(f"Step {i}, MSE Loss: {mse_loss}")
            mse_losses.append(mse_loss)
        return mse_losses

    def compute_mse_loss(self, X, y):
        y_cap = self.predict(X)
        mse_loss = np.mean((y - y_cap) ** 2)
        return mse_loss

    def update_weights(self, X, y):
        number_of_samples = X.shape[0]

        d_w = - (2/number_of_samples) * X.T.dot(y - self.predict(X))

        d_b = - (2/number_of_samples) * np.sum(y - self.predict(X))

        self.weights = self.weights - self.lr * d_w
        self.bias = self.bias - self.lr * d_b

    def __repr__(self):
        return f"LinearRegression(weights={self.weights}, bias={self.bias}, lr={self.lr})"

