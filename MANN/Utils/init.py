"""Weight initialisation."""

import tensorflow as tf


def glorot_uniform(shape):
    """Glorot (Xavier) uniform: U(-limit, limit) with limit = sqrt(6 / (fan_in + fan_out)).

    Keeps the size of activations roughly constant from layer to layer.
    """
    fan_in, fan_out = shape
    limit = (6. / (fan_in + fan_out)) ** 0.5
    return tf.random.uniform(shape, -limit, limit)
