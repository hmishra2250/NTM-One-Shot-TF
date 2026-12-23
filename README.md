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

A CPU is enough. On a recent laptop processor (Core i7-14700HX) it does about 1,000 training steps a minute, so the default 20,000 steps take roughly 25 minutes.

## Results

Accuracy on 659 characters the network never saw in training, after 20,000 steps with the default settings (average of two runs):

| Time the character appears | 1st | 2nd | 3rd | 5th | 10th |
| --- | --- | --- | --- | --- | --- |
| **This code** | 27.6% | **69.2%** | 77.1% | 81.6% | 85.1% |
| Paper | 36.4% | 82.8% | 91.0% | 94.9% | 98.1% |

**How to read it.** The 1st time is a guess, since the network has not been told the label yet (chance is 20%). The 2nd time is the one-shot result: it has seen exactly one example. After that it keeps improving as more examples arrive.

**Why it is below the paper.** These are not like-for-like runs. The paper trained on more characters (1,200 instead of 964), with shifted and rotated copies and extra classes made by turning characters 90, 180 and 270 degrees. The runs above used none of that, and they do better on training characters (78% the 2nd time, 90% the 10th), so some overfitting is likely. `--max-shift` and `--max-rotation` turn on the first part.

## What was wrong with the 2017 version

If you used the old code, these are worth knowing. The next section shows how much they matter.

| 2017 | Paper and current code |
| --- | --- |
| New memories overwrote the **most**-used slots, because `top_k` returns the largest values | Overwrite the least-used slots (eq. 21) |
| Softmax was applied twice, in the model and again in the loss, so the loss could never fall below 0.90 | Softmax once (eq. 24) |
| All 16 sequences in a batch shared the same characters and labels | Each sequence is its own episode |
| Heads wrote a separate vector `a_t` | Heads write their key (eq. 23) |
| Sigmoid for the LSTM candidate, usage decay 0.95 | tanh (eq. 13), 0.99 |
| Accuracy was measured on training characters, right after training on them | Measured on the separate evaluation alphabets |
| Random shifts were computed and then ignored, and rotation angles in radians were read as degrees | Both work |

### How much did it matter?

I trained the current code again with old mistakes put back, twice each, with the same 20,000 steps and the same test:

| | 2nd time | 5th | 10th |
| --- | --- | --- | --- |
| Current code | 69.2% | 81.6% | 85.1% |
| Only the most-used-slot mistake | 69.3% | 81.1% | 83.5% |
| That one, plus double softmax, shared characters, sigmoid and 0.95 | 46.3% | 48.3% | 47.2% |

Together the mistakes are costly: the network was still close to guessing after 10,000 steps, though it was still improving when the runs ended. The surprise is the first one. It looks like the worst bug in the list, yet on this task it makes almost no difference. I did not test the others one at a time, so I cannot say which of them does the damage.

One difference from the paper remains: each head gets its own least-used slot, where equation 21 marks the same four slots for every head.

## Common questions

**Why is there one memory per sequence in the batch?** The memory belongs to an episode, not to the model. It starts blank, is filled while the episode runs, and is thrown away afterwards. Only the weights are kept, so the batch size can differ between training and testing.

**Why do the write weights use the read weights of the *previous* step?** The write happens before the read within a step, so the current read weights do not exist yet. Writing to the slot that was just read lets the network add the label, which arrives one step late, to the drawing it belongs to.

**What are the odd-looking limits in the weight initialisation?** Glorot (Xavier) initialisation, see [`init.py`](MANN/Utils/init.py).

## Credits

The 2017 version was ported from Tristan Deleu's Theano implementation, [ntm-one-shot](https://github.com/tristandeleu/ntm-one-shot) (MIT). Its episode generator and image handling were taken over almost unchanged, and the current ones still follow the same design. Checkpointing was first proposed by [@dhruvramani](https://github.com/dhruvramani) in [#8](https://github.com/hmishra2250/NTM-One-Shot-TF/pull/8), and [@arsenious](https://github.com/arsenious) pointed out differences from the paper in [#3](https://github.com/hmishra2250/NTM-One-Shot-TF/issues/3).

[MIT License](LICENSE). The paper and dataset have their own terms.
