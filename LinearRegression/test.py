from main import LinearRegression
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

scaler_X = StandardScaler()
scaler_y = StandardScaler()

data = fetch_california_housing()
X, y = data.data, data.target

X_scaled = scaler_X.fit_transform(X)
y_scaled = scaler_y.fit_transform(y.reshape(-1, 1)).flatten()

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_scaled, test_size=0.2, random_state=42)
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression(lr=0.01)
print(model)
history = model.train(X_train, y_train, training_steps=1000)

y_pred = model.predict(X_test)
r2 = r2_score(y_test, y_pred)
print(f"R^2 Score: {r2}")

plt.plot(history)
plt.xlabel("Training Steps")
plt.ylabel("MSE Loss")
plt.title("Training Loss Over Time")
plt.show()