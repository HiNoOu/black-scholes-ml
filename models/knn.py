import numpy as np

class KNNRegressor:
    def __init__(self, k=5, p=2, weights='uniform'):
        """
        Dynamic KNN Regressor from scratch.
        
        Parameters:
        - k (int): Number of nearest neighbors.
        - p (int): Minkowski distance metric power (1 = Manhattan, 2 = Euclidean).
        - weights (str): 'uniform' for equal weighting, or 'distance' to weight by 1/distance.
        """
        self.k = k
        self.p = p
        self.weights = weights
        self.X_train = None
        self.y_train = None

    def fit(self, X, y):
        self.X_train = X
        self.y_train = y

    def _predict_single(self, x_test):
        # 1. Dynamic Minkowski Distance calculation
        if self.p == 1:
            distances = np.sum(np.abs(self.X_train - x_test), axis=1)
        elif self.p == 2:
            distances = np.sqrt(np.sum((self.X_train - x_test)**2, axis=1))
        else:
            distances = np.sum(np.abs(self.X_train - x_test)**self.p, axis=1)**(1 / self.p)

        # 2. Extract indices and distances of top k nearest neighbors
        k_indices = np.argsort(distances)[:self.k]
        k_distances = distances[k_indices]
        k_targets = self.y_train[k_indices]

        # 3. Dynamic Weighting Logic
        if self.weights == 'uniform':
            return np.mean(k_targets)
        
        elif self.weights == 'distance':
            # Add small epsilon (1e-5) to prevent division by zero for exact matches
            w = 1.0 / (k_distances + 1e-5)
            # Weighted average formula: sum(w * y) / sum(w)
            return np.sum(w * k_targets) / np.sum(w)

        else:
            raise ValueError(f"Unknown weight type: {self.weights}. Pick 'uniform' or 'distance'.")

    def predict(self, X_test):
        return np.array([self._predict_single(x) for x in X_test])