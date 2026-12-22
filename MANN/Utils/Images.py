"""Loading and augmenting Omniglot drawings."""

import functools

import numpy as np
from PIL import Image
from scipy.ndimage import rotate, shift as translate


@functools.lru_cache(maxsize=None)
def load_image(path, size=(20, 20)):
    """The common case: no augmentation. Cached, since episodes reuse images."""
    return load_transform(path, size=size)


def load_transform(path, angle=0., shift=(0, 0), size=(20, 20)):
    """Load a drawing as a float array: 0 for paper, up to 1 for ink.

    angle is in degrees and shift in pixels of the original 105x105 image.
    """
    with Image.open(path) as image:
        # Files are black ink on white. Invert first, so the corners uncovered by
        # rotating or shifting fill with 0, which is blank paper.
        ink = 1. - np.asarray(image.convert("L"), dtype=np.float32) / 255.
    if angle:
        ink = rotate(ink, angle, reshape=False, order=1)
    if any(shift):
        ink = translate(ink, shift, order=1)

    small = np.asarray(Image.fromarray(ink).resize(size, Image.BILINEAR))
    # Shrinking 105 -> 20 averages thin strokes away; stretch back to full contrast.
    peak = small.max()
    return small / peak if peak > 0 else small
