import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import ConfusionMatrixDisplay
from arvore_decisao import avaliar_classificacao
import matplotlib.pyplot as plt

class MulticlassLogisticRegressionSGD:
    def __init__(self, learning_rate=0.01, num_epocas=100):
        self.lr = learning_rate
        self.epocas = num_epocas
        self.pesos = None
        self.offset = None
        self.loss_history = []

    def _softmax(self, z):
        exp_z = np.exp(z - np.max(z, axis=-1, keepdims=True))
        return exp_z / np.sum(exp_z, axis=-1, keepdims=True)

    def fit(self, X, y, num_classes):
        y = np.asarray(y, dtype=int)

        self.pesos = np.zeros((X.shape[1], num_classes))
        self.offset = np.zeros(num_classes)
        self.loss_history =  []

        Y = np.eye(num_classes)[y]  # One-hot encoding

        for _ in range(self.epocas):
            for x, target in zip(X, Y):
                probabilidades = self._softmax(x @ self.pesos + self.offset)
                erro = probabilidades - target

                self.pesos -= self.lr * np.outer(x, erro)
                self.offset -= self.lr * erro

            logits = X @ self.pesos + self.offset
            custo = np.mean(np.logaddexp.reduce(logits, axis=1) - logits[np.arange(len(y)), y])
            self.loss_history.append(custo)

        return self

    def predict(self, X):
        probabilidades = self._softmax(X @ self.pesos + self.offset)
        return np.argmax(probabilidades, axis=1)


# R7.a
def treinar_rl(Xtrain, ytrain, learning_rate=0.01, num_epocas=50):
    scaler = StandardScaler()
    Xtrain = scaler.fit_transform(Xtrain)

    modelo = MulticlassLogisticRegressionSGD(learning_rate, num_epocas)
    modelo.fit(Xtrain, ytrain, num_classes=5)

    return modelo, scaler



