"""Run with: python -m pytest"""

import numpy as np
import pytest
import tensorflow as tf
from PIL import Image

from MANN.Model import MANN
from MANN.Utils.Generator import OmniglotGenerator
from MANN.Utils.Images import load_transform
from MANN.Utils.Metrics import accuracy_by_instance


@pytest.fixture
def model():
    tf.keras.utils.set_random_seed(0)
    return MANN(input_size=9, nb_class=3, memory_shape=(8, 5), controller_size=6, nb_reads=2)


def episode(batch_size=2, steps=6):
    rng = np.random.default_rng(0)
    images = rng.random((batch_size, steps, 9), dtype=np.float32)
    return images, rng.integers(0, 3, (batch_size, steps), dtype=np.int32)


# --- Model ---

def test_writes_go_to_the_least_used_slots(model):
    """The 2017 bug: the most-used slots were picked instead."""
    usage = tf.constant([[5., 4., .1, 3., 2., .2, 6., 7.]])
    np.testing.assert_array_equal(tf.argmax(model.least_used_slots(usage), axis=2), [[2, 5]])


def test_step_blanks_only_the_least_used_slot(model):
    old = tf.random.uniform((1, 8, 5))
    state = model.initial_state(1)._replace(
        memory=old, usage=tf.constant([[5., 4., .1, 3., 2., .2, 6., 7.]]))
    # Close the write gate on nothing and make the keys zero, so only erasing is left.
    model.W_key.assign(tf.zeros_like(model.W_key))
    new = model.step(state, tf.zeros((1, 12))).memory.numpy()
    np.testing.assert_allclose(new[0, 2], 0.)
    untouched = [0, 1, 3, 4, 5, 6, 7]
    np.testing.assert_allclose(new[0, untouched], old.numpy()[0, untouched])


def test_read_weights_are_a_distribution(model):
    state = model.step(model.initial_state(2), tf.random.uniform((2, 12)))
    np.testing.assert_allclose(tf.reduce_sum(state.read_weights, axis=2), np.ones((2, 2)), rtol=1e-5)


def test_a_label_only_influences_later_predictions(model):
    images, labels = episode()
    changed = labels.copy()
    changed[:, 3] = (changed[:, 3] + 1) % 3
    before, after = model(images, labels).numpy(), model(images, changed).numpy()
    assert before.shape == (2, 6, 3)
    np.testing.assert_array_equal(before[:, :4], after[:, :4])  # up to and including step 3
    assert not np.allclose(before[:, 4], after[:, 4])


def test_every_weight_gets_a_gradient(model):
    images, labels = episode()
    with tf.GradientTape() as tape:
        loss = tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(
            labels, model(images, labels)))
    for variable, gradient in zip(model.trainable_variables,
                                  tape.gradient(loss, model.trainable_variables)):
        assert gradient is not None and np.any(gradient.numpy()), variable.name


# --- Metric ---

def test_accuracy_by_instance():
    labels = tf.constant([[0, 1, 0, 1], [1, 1, 0, 0]])
    predictions = tf.constant([[1, 0, 0, 1], [1, 1, 1, 0]])
    # 1st appearances: wrong, wrong, right, wrong. 2nd appearances: all right.
    np.testing.assert_allclose(accuracy_by_instance(predictions, labels, 2, 2), [.25, 1.])


# --- Data ---

def draw(path, column):
    """A 105x105 white image with one black vertical bar."""
    pixels = np.full((105, 105), 255, dtype=np.uint8)
    pixels[:, column:column + 10] = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(path)


@pytest.fixture(params=["", "images_background"])
def dataset(tmp_path, request):
    """Both ways people unpack the archive (issues #1, #5 and #7)."""
    for character in range(6):
        for drawing in range(4):
            draw(tmp_path / request.param / "alphabet" / ("character%d" % character)
                 / ("%d.png" % drawing), column=character * 15)
    return tmp_path


def test_episodes(dataset):
    generator = OmniglotGenerator(dataset, batch_size=3, nb_class=5, nb_samples_per_class=2, seed=0)
    images, labels = next(generator)
    assert images.shape == (3, 10, 400) and labels.shape == (3, 10)
    assert images.min() >= 0. and images.max() <= 1.
    np.testing.assert_array_equal(np.sort(labels, axis=1), [[0, 0, 1, 1, 2, 2, 3, 3, 4, 4]] * 3)
    for episode_images, episode_labels in zip(images, labels):
        for label in range(5):  # both drawings of a class show the same character
            first, second = episode_images[episode_labels == label]
            np.testing.assert_array_equal(first, second)
    # Each sequence is its own episode, not one episode repeated across the batch.
    means = [[images[b][labels[b] == c].mean(axis=0).argmax() for c in range(5)] for b in range(3)]
    assert means[0] != means[1] or means[1] != means[2]


def test_missing_and_too_small_datasets_are_explained(tmp_path, dataset):
    with pytest.raises(FileNotFoundError, match="README"):
        OmniglotGenerator(tmp_path / "nowhere")
    with pytest.raises(ValueError, match="found 6"):
        OmniglotGenerator(dataset, nb_class=7, nb_samples_per_class=2)


def test_ink_is_one_and_shifting_moves_it(tmp_path):
    draw(tmp_path / "bar.png", column=0)
    image = load_transform(tmp_path / "bar.png")
    assert image[10, 0] == 1. and image[10, 10] == 0.
    shifted = load_transform(tmp_path / "bar.png", shift=(0, 50))
    assert shifted[10, 0] == 0. and shifted[10, 10] == 1.
