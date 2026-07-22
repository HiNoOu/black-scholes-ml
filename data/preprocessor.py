import numpy as np

def train_test_split(X,y,train_ratio=0.8):
    n_samples = len(X)
    split_idx = int(n_samples*train_ratio)

    X_train = X[:split_idx]
    X_test = X[split_idx:]

    y_train = y[:split_idx]
    y_test = y[split_idx:]

    return X_train,X_test,y_train,y_test

class Std_Scaler:
    def __init__(self):
        # We create empty slots attached to THIS scaler object
        self.mean = None
        self.std = None

    def fit(self,X):
        # We calculate mean & std from X_train, and SAVE them into 'self'
        self.mean = np.mean(X,axis=0)
        self.std = np.std(X,axis=0)
        pass

    def transform(self,X):
        return (X-self.mean)/self.std
        

    def fit_transform(self, X):
        # Fit on X, then return transformed X
        self.fit(X)
        return self.transform(X)


    