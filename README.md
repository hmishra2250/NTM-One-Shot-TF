# One-shot learning with a memory-augmented neural network

Show a person one example of an unfamiliar letter and they will recognise the next one. Ordinary neural networks need thousands. This is a small, commented TensorFlow implementation of a model that comes closer: [*One-shot Learning with Memory-Augmented Neural Networks*](https://arxiv.org/abs/1605.06065) (Santoro et al., 2016), a descendant of the Neural Turing Machine.

> **Status: finished, not maintained.** Written by Himadri Mishra in 2017 for Python 2 and TensorFlow 0.12/1.1. In December 2026 it was rewritten for Python 3 and TensorFlow 2, and several mistakes were fixed. The original is in [`legacy/`](legacy/). This is code to learn from. For real few-shot problems there are simpler and stronger methods today, starting with Prototypical Networks.

## The idea

The network plays a guessing game. In each **episode** it sees 50 drawings of 5 characters it may never have met, in random order, and has to name each one with a label from 0 to 4. It is told the right answer only one step later:

```
step        1        2        3        4       ...
sees       [ア]     [ઝ]      [ア]     [ઝ]
is told     -     "that was 3" "that was 0" "that was 3"
must say    ?        ?        3        0
```

Labels are dealt out again in every episode, so nothing about "ア is 3" is worth remembering in the weights. What the weights learn is a *procedure*: store each drawing in an external memory, attach the label when it arrives, and look it up when something similar appears.

The memory is a matrix of 128 slots. At every step, each of four heads

1. **writes** to the slot it just read (to update it) or to the slot used least recently (to store something new), and
2. **reads** a mix of the slots that look most like its current key.

All of this is differentiable, so it trains with ordinary gradient descent.

## Read the code

It is about 400 lines, comments included. In this order:

| File | What it does |
| --- | --- |
| [`MANN/Model.py`](MANN/Model.py) | The model. `step()` is the whole algorithm, with the paper's equation numbers |
| [`MANN/Utils/similarities.py`](MANN/Utils/similarities.py) | How a head finds matching slots |
| [`MANN/Utils/Generator.py`](MANN/Utils/Generator.py) | Builds episodes from the dataset |
| [`MANN/Utils/Metrics.py`](MANN/Utils/Metrics.py) | Accuracy on the 1st, 2nd, ... time a character appears |
| [`Omniglot.py`](Omniglot.py) | Training and evaluation |
| [`tests/test_mann.py`](tests/test_mann.py) | What each part is supposed to do |

## Run it

Tested with Python 3.12 and TensorFlow 2.22. First [download Omniglot](data/omniglot/README.md) (16 MB), then:

```bash
pip install -r requirements.txt
python Omniglot.py               # train, then test on characters it has never seen
python Omniglot.py --help        # episode size, augmentation, checkpoints, ...
python -m pytest                 # optional
```

A CPU is enough, but training takes hours.

### Reading the output

```
  instance        1      2      3  ...     10
  accuracy    33.7%  25.8%  24.5%  ...  21.0%
```

Accuracy is split by how often a character has already appeared in the episode. **Instance 1** is a guess, since the network has not been told the label yet (20% by chance, a little more by ruling out labels already taken). **Instance 2** is the one-shot result: the network has seen exactly one example. The numbers above are from early training, before it has learned to use its memory.

## What was wrong with the 2017 version

If you used the old code, these are worth knowing.

| 2017 | Paper and current code |
| --- | --- |
| New memories overwrote the **most**-used slots, because `top_k` returns the largest values | Overwrite the least-used slots (eq. 21) |
| Softmax was applied twice, in the model and again in the loss, so the loss could never fall below 0.90 | Softmax once (eq. 24) |
| All 16 sequences in a batch shared the same characters and labels | Each sequence is its own episode |
| Heads wrote a separate vector `a_t` | Heads write their key (eq. 23) |
| Sigmoid for the LSTM candidate, usage decay 0.95 | tanh (eq. 13), 0.99 |
| Accuracy was measured on training characters, right after training on them | Measured on the separate evaluation alphabets |
| Random shifts were computed and then ignored, and rotation angles in radians were read as degrees | Both work |

One difference from the paper remains: each head gets its own least-used slot, where equation 21 marks the same four slots for every head.

## Common questions

**Why is there one memory per sequence in the batch?** The memory belongs to an episode, not to the model. It starts blank, is filled while the episode runs, and is thrown away afterwards. Only the weights are kept, so the batch size can differ between training and testing.

**Why do the write weights use the read weights of the *previous* step?** The write happens before the read within a step, so the current read weights do not exist yet. Writing to the slot that was just read lets the network add the label, which arrives one step late, to the drawing it belongs to.

**What are the odd-looking limits in the weight initialisation?** Glorot (Xavier) initialisation, see [`init.py`](MANN/Utils/init.py).

## Credits

The 2017 version was ported from Tristan Deleu's Theano implementation, [ntm-one-shot](https://github.com/tristandeleu/ntm-one-shot) (MIT). Its episode generator and image handling were taken over almost unchanged, and the current ones still follow the same design. Checkpointing was first proposed by [@dhruvramani](https://github.com/dhruvramani) in [#8](https://github.com/hmishra2250/NTM-One-Shot-TF/pull/8), and [@arsenious](https://github.com/arsenious) pointed out differences from the paper in [#3](https://github.com/hmishra2250/NTM-One-Shot-TF/issues/3).

[MIT License](LICENSE). The paper and dataset have their own terms.
