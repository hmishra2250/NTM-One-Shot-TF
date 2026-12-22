"""How a read head decides which memory slots match its key."""

import tensorflow as tf


def cosine_similarity(keys, memory, eps=1e-6):
    """Cosine similarity of every key with every slot (eq. 2).

    keys: (B, R, W), memory: (B, N, W). Returns (B, R, N), values in [-1, 1].
    """
    dot = tf.matmul(keys, memory, transpose_b=True)
    keys_sq = tf.reduce_sum(tf.square(keys), axis=2)[:, :, None]
    memory_sq = tf.reduce_sum(tf.square(memory), axis=2)[:, None, :]
    # eps sits inside the root: a blank slot scores 0 instead of dividing by 0.
    return dot / tf.sqrt(keys_sq * memory_sq + eps)
