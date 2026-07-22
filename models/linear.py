import numpy as np

class LinearRegression:
    def __init__(self):
        self.weights = None
        self.intercept = None

    def fit(self,X,y):
        X_b = np.c_[np.ones((X.shape[0],1)),X]
        beta = np.linalg.inv(X_b.T@X_b)@ X_b.T @y
        self.intercept = beta[0]
        self.weights= beta[1:]

    def predict(self,X):
        y = X@self.weights + self.intercept
        return y