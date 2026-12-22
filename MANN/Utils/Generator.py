"""Builds one-shot episodes out of the Omniglot folders."""

import os

import numpy as np

from .Images import load_image, load_transform


def find_character_folders(data_folder):
    """Every folder below data_folder that directly holds .png drawings.

    Omniglot is laid out as <alphabet>/<character>/<drawing>.png. Searching for the
    drawings, not a fixed depth, means it does not matter whether the archive was
    unpacked with or without its top-level images_background folder.
    """
    folders = sorted(root for root, _, files in os.walk(data_folder)
                     if any(name.endswith(".png") for name in files))
    if not folders:
        raise FileNotFoundError(
            "No Omniglot drawings under %r. See data/omniglot/README.md." % data_folder)
    return folders


class OmniglotGenerator:
    """Endless iterator over batches of episodes.

    Each batch is (images, labels) with shapes (B, T, pixels) and (B, T), where
    T = nb_class * nb_samples_per_class.

    max_rotation (degrees) and max_shift (pixels) augment each drawing at random.
    The paper used 11.25 degrees and 10 pixels; both are off by default.
    """

    def __init__(self, data_folder, batch_size=16, nb_class=5, nb_samples_per_class=10,
                 max_rotation=0., max_shift=0., img_size=(20, 20), seed=None):
        self.characters = []
        for folder in find_character_folders(data_folder):
            drawings = [os.path.join(folder, name) for name in sorted(os.listdir(folder))
                        if name.endswith(".png")]
            if len(drawings) >= nb_samples_per_class:
                self.characters.append(drawings)
        if len(self.characters) < nb_class:
            raise ValueError("Need %d characters with %d drawings each, found %d in %r." % (
                nb_class, nb_samples_per_class, len(self.characters), data_folder))

        self.batch_size = batch_size
        self.nb_class = nb_class
        self.nb_samples_per_class = nb_samples_per_class
        self.max_rotation = max_rotation
        self.max_shift = max_shift
        self.img_size = img_size
        self.rng = np.random.default_rng(seed)

    def __iter__(self):
        return self

    def __next__(self):
        episodes = [self.sample_episode() for _ in range(self.batch_size)]
        images, labels = zip(*episodes)
        return np.stack(images), np.stack(labels)

    def sample_episode(self):
        """Pick characters, give them arbitrary labels, and shuffle their drawings.

        Labels only mean something inside one episode: the same character can be 0
        here and 3 in the next. The network therefore cannot store the answer in its
        weights and has to use its memory.
        """
        characters = self.rng.choice(len(self.characters), self.nb_class, replace=False)
        samples = [(label, path)
                   for label, character in enumerate(characters)
                   for path in self.rng.choice(self.characters[character],
                                               self.nb_samples_per_class, replace=False)]
        self.rng.shuffle(samples)
        images = np.stack([self.load(str(path)).ravel() for _, path in samples])
        labels = np.array([int(label) for label, _ in samples], dtype=np.int32)
        return images, labels

    def load(self, path):
        if not self.max_rotation and not self.max_shift:
            return load_image(path, self.img_size)
        return load_transform(
            path,
            angle=self.rng.uniform(-self.max_rotation, self.max_rotation),
            shift=self.rng.uniform(-self.max_shift, self.max_shift, size=2),
            size=self.img_size)
