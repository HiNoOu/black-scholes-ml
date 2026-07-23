import numpy as np
from itertools import combinations_with_replacement


class PolynomialFeatures:
    def __init__(self,degree=2, include_bias = False):
        self.degree = degree
        self.include_bias = include_bias
        self.combinations = []


    def fit_transform(self,X):
        n_samples, n_features = X.shape
        combo_list = []

        if self.include_bias:
            combo_list.append(np.ones((n_samples, 1)))

        for d in range(1, self.degree + 1):
            for combos in combinations_with_replacement(range(n_features), d):
                new_col = np.prod(X[:, combos], axis=1, keepdims=True)
                combo_list.append(new_col)

        return np.hstack(combo_list)

    def transform(self, X):
        return self.fit_transform(X)