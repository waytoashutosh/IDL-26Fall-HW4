import numpy as np


class Softmax:
    """
    A generic Softmax activation function that can be used for any dimension.
    """
    def __init__(self, dim=-1):
        """
        :param dim: Dimension along which to compute softmax (default: -1, last dimension)
        DO NOT MODIFY
        """
        self.dim = dim

    def forward(self, Z):
        """
        :param Z: Data Z (*) to apply activation function to input Z.
        :return: Output returns the computed output A (*).
        """
        if not -Z.ndim <= self.dim < Z.ndim:
            raise ValueError("Softmax dimension is out of range")
        shifted = Z - np.max(Z, axis=self.dim, keepdims=True)
        exponentials = np.exp(shifted)
        self.A = exponentials / np.sum(exponentials, axis=self.dim, keepdims=True)
        return self.A

    def backward(self, dLdA):
        """
        :param dLdA: Gradient of loss wrt output
        :return: Gradient of loss with respect to activation input
        """
        weighted_sum = np.sum(dLdA * self.A, axis=self.dim, keepdims=True)
        return self.A * (dLdA - weighted_sum)
