from .linear import Linear
from .scaled_dot_product_attention import ScaledDotProductAttention
import numpy as np
from typing import Optional

class GroupedQueryAttention:
    """
    Grouped Query Attention
    """
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        num_kv_heads: int,
    ) -> None:
        """
        :param embed_dim: Embedding dimension
        :param num_heads: Number of query heads
        :param num_kv_heads: Number of key/value heads shared across query groups
        """
        # DO NOT MODIFY
        if embed_dim <= 0:
            raise ValueError("embed_dim must be positive")
        if num_heads <= 0:
            raise ValueError("num_heads must be positive")
        if num_kv_heads <= 0:
            raise ValueError("num_kv_heads must be positive")
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")
        if num_heads % num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads")

        # Initialize parameters and layers
        # DO NOT MODIFY
        self.embed_dim     = embed_dim
        self.num_heads     = num_heads
        self.num_kv_heads  = num_kv_heads
        self.head_dim      = embed_dim // num_heads
        self.num_kv_groups = num_heads // num_kv_heads

        self.attention = ScaledDotProductAttention()
        kv_dim = self.num_kv_heads * self.head_dim
        self.q_proj = Linear(embed_dim, embed_dim)
        self.k_proj = Linear(embed_dim, kv_dim)
        self.v_proj = Linear(embed_dim, kv_dim)
        self.out_proj = Linear(embed_dim, embed_dim)

    def init_weights(
        self,
        Wq: np.ndarray,
        bq: np.ndarray,
        Wk: np.ndarray,
        bk: np.ndarray,
        Wv: np.ndarray,
        bv: np.ndarray,
        Wo: np.ndarray,
        bo: np.ndarray,
    ) -> None:
        """
        Initialize the weights and biases with the given values.
        Note that Wk and Wv are shaped for the compact key/value heads.
        """
        # Initialize your linear layers (DO NOT MODIFY)
        self.q_proj.init_weights(Wq, bq)
        self.k_proj.init_weights(Wk, bk)
        self.v_proj.init_weights(Wv, bv)
        self.out_proj.init_weights(Wo, bo)

    def forward(
        self,
        query: np.ndarray,
        key: np.ndarray,
        value: np.ndarray,
        key_padding_mask: Optional[np.ndarray] = None,
        attn_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        :param query: (N, L, E)
        :param key: (N, S, E)
        :param value: (N, S, E)
        :param key_padding_mask: (N, S) where 1/True indicates positions to ignore
        :param attn_mask: (L, S) where 1/True indicates positions to ignore
        :return: (N, L, E)
        """

        self.N, self.L, self.E = query.shape
        self.S = key.shape[1]

        q = self._split_heads(self.q_proj.forward(query))
        k = self._split_heads(self.k_proj.forward(key), self.num_kv_heads)
        v = self._split_heads(self.v_proj.forward(value), self.num_kv_heads)

        mask = self._merge_masks(key_padding_mask, attn_mask)
        attended = self.attention.forward(q, self._repeat_kv(k), self._repeat_kv(v), mask)
        return self.out_proj.forward(self._concat_heads(attended))

    def backward(
        self,
        d_output: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Backward pass for grouped query attention.
        """

        d_heads = self._split_heads(self.out_proj.backward(d_output))
        d_q, d_k, d_v = self.attention.backward(d_heads)
        d_k = self._sum_kv_gradients(d_k)
        d_v = self._sum_kv_gradients(d_v)
        return (
            self.q_proj.backward(self._concat_heads(d_q)),
            self.k_proj.backward(self._concat_heads(d_k)),
            self.v_proj.backward(self._concat_heads(d_v)),
        )

    def _merge_masks(
        self,
        key_padding_mask: Optional[np.ndarray],
        attn_mask: Optional[np.ndarray],
    ) -> Optional[np.ndarray]:
        """
        Merge two mask types into a single mask.
        The masks are applied after the key/value heads have been repeated.
        """
        attention_mask = None if attn_mask is None else attn_mask[None, None, :, :]
        if key_padding_mask is None:
            return attention_mask
        key_mask = key_padding_mask[:, None, None, :]
        if attention_mask is None:
            return key_mask
        return np.logical_or(key_mask, attention_mask)

    def _split_heads(
        self,
        x: np.ndarray,
        num_heads: Optional[int] = None,
    ) -> np.ndarray:
        """
        Reshape tensor for multi-head attention.
        Query is split into num_heads, key and value into num_kv_heads.
        :param x: (N, T, num_heads * head_dim)
        :return: (N, num_heads, T, head_dim)
        """
        # Select the head count for this call (DO NOT MODIFY)
        num_heads = self.num_heads if num_heads is None else num_heads

        batch_size, length, _ = x.shape
        return x.reshape(batch_size, length, num_heads, self.head_dim).transpose(0, 2, 1, 3)

    def _concat_heads(self, x: np.ndarray) -> np.ndarray:
        """
        Concatenate the last dimension into (num_heads, d_k).
        Transpose to move num_heads dimension to the back.
        This is used on both query heads and compact key/value heads,
        so do not assume which head count x carries.
        :param x: (N, num_heads, T, embed_dim // num_heads)
        :return: (N, T, embed_dim)
        """
        batch_size, num_heads, length, head_dim = x.shape
        return x.transpose(0, 2, 1, 3).reshape(batch_size, length, num_heads * head_dim)

    def _repeat_kv(self, x: np.ndarray) -> np.ndarray:
        """
        Repeat each key/value head for the query heads that share it.
        :param x: (N, num_kv_heads, S, head_dim)
        :return: (N, num_heads, S, head_dim)
        """
        return np.repeat(x, self.num_kv_groups, axis=1)

    def _sum_kv_gradients(self, x: np.ndarray) -> np.ndarray:
        """
        Reduce repeated key/value gradients back to compact heads.
        :param x: (N, num_heads, S, head_dim)
        :return: (N, num_kv_heads, S, head_dim)
        """
        batch_size, _, length, head_dim = x.shape
        groups = x.reshape(batch_size, self.num_kv_heads, self.num_kv_groups, length, head_dim)
        return groups.sum(axis=2)
