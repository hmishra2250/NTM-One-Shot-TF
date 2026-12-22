# The 2017 code

The original implementation, unchanged, for Python 2 and TensorFlow 1.1. It does not run on anything current and contains the mistakes listed in the [main README](../README.md#what-was-wrong-with-the-2017-version). Use the code in the parent folder instead.

`Examples/` holds a slightly older copy of `Omniglot.py`. `testing.py` and `TestUpd.py` are the scratch files I used to try out the accuracy metric and tensor updates.

Parts of `MANN/`, mainly the episode generator, image handling and weight initialisation, come from [ntm-one-shot](https://github.com/tristandeleu/ntm-one-shot) by Tristan Deleu, used under the MIT License in [`LICENSE-ntm-one-shot`](LICENSE-ntm-one-shot).
