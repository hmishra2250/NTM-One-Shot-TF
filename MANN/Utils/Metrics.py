"""Accuracy, split by how often the class has already been seen."""

import tensorflow as tf


def accuracy_by_instance(predictions, labels, nb_class, nb_samples_per_class):
    """Accuracy on the 1st, 2nd, ... k-th appearance of a class in its episode.

    This is the number to look at in one-shot learning. The 1st instance can only
    be a guess (about 1 / nb_class). The 2nd is the one-shot result: one example
    has been seen. Later instances show how quickly the network improves.

    predictions, labels: (B, T) ints. Returns (nb_samples_per_class,) floats.
    """
    one_hot = tf.one_hot(labels, nb_class, dtype=tf.int32)
    # How many times each step's class appeared earlier in the same episode.
    seen_before = tf.cumsum(one_hot, axis=1, exclusive=True)
    instance = tf.reduce_sum(seen_before * one_hot, axis=2)

    correct = tf.cast(tf.equal(tf.cast(predictions, labels.dtype), labels), tf.float32)
    return tf.math.unsorted_segment_mean(
        tf.reshape(correct, [-1]), tf.reshape(instance, [-1]), nb_samples_per_class)
