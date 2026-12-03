import numpy as np
from .activation import Softmax

class ScaledDotProductAttention:
    """
    Scaled Dot Product Attention
    """ 
    def __init__(self):
        '''
        Initialize the ScaledDotProductAttention class.
        '''
        # Initialize your softmax layer
        # What dimension should you pass to the softmax constructor?
        self.eps = 1e10 # DO NOT MODIFY
        self.softmax = Softmax(dim=-1)
        
    
    def forward(self, Q, K, V, mask=None):
        """
        :param Q: Query matrix of shape (N, ..., H, L, E) where L is target sequence length
        :param K: Key matrix of shape (N, ..., H, S, E) where S is source sequence length
        :param V: Value matrix of shape (N, ..., H, S, Ev) where Ev is value dimension
        :param mask: Boolean mask matrix of shape (N, ..., H, L, S) or broadcastable shape where 1/True indicates a position to ignore
        :return: Output matrix of shape (N, ..., H, L, Ev)
        """
        self.Q = Q
        self.K = K
        self.V = V
        self.mask = None if mask is None else np.asarray(mask, dtype=bool)
        self.scale = np.sqrt(K.shape[-1])
        scaled_scores = (Q @ np.swapaxes(K, -1, -2)) / self.scale

        if self.mask is not None:
            fully_masked = np.all(np.broadcast_to(self.mask, scaled_scores.shape), axis=-1, keepdims=True)
            scaled_scores = np.where(self.mask, -np.inf, scaled_scores)
            # Softmax needs a finite input for empty rows. Clear those rows afterward.
            scaled_scores = np.where(fully_masked, 0.0, scaled_scores)

        self.attention_scores = self.softmax.forward(scaled_scores)
        if self.mask is not None:
            self.attention_scores *= ~fully_masked
        return self.attention_scores @ V

    def backward(self, d_output):
        """
        :param d_output: Gradient of loss wrt output of shape (N, ..., H, L, Ev)
        :return: Gradient of loss wrt input Q, K, V
        """
        # Calculate gradients for V
        d_V = ( np.swapaxes(self.attention_scores, -1, -2) @ d_output)
        
        # Calculate gradients for attention scores
        d_attention_scores = ( d_output @ np.swapaxes(self.V, -1, -2))

        d_scaled_dot_product = self.softmax.backward(d_attention_scores)
        
        # Scale gradients by sqrt(d_k)
        if self.mask is not None:
            d_scaled_dot_product = np.where(self.mask, 0, d_scaled_dot_product)

        # backward through scaling
        d_scaled_dot_product = ( d_scaled_dot_product / self.scale)

        # calculate gradients for Q
        d_Q = d_scaled_dot_product @ self.K

        d_K = ( np.swapaxes(d_scaled_dot_product, -1, -2) @ self.Q)

        # Return gradients for Q, K, V
        return d_Q, d_K, d_V
