# One-shot learning with external memory

A TensorFlow implementation of *One-shot Learning with Memory-Augmented Neural Networks*, built by **Himadri Mishra in 2017**. The project explores how a neural network can use an external memory to recognize new character classes from examples within an episode.

The implementation combines an LSTM controller, memory reads and writes, and an Omniglot experiment. It remains here as an early research project, with the original code and implementation history available to inspect.

## The idea

Each step pairs a character image with the **previous step's label**. The network must predict the current label using what it has learned and stored so far. Labels are supplied with a delay, so the current answer is not part of the current input.

The [model implementation](MANN/Model.py) makes that mechanism explicit, from the shifted labels to the recurrent controller and memory updates. The example uses five character classes per episode and tracks accuracy by the number of times a class has appeared.

## Explore the implementation

| Start here | What to look for |
| --- | --- |
| [Memory-augmented model](MANN/Model.py) | LSTM controller, external memory, cosine similarity reads, and memory updates |
| [Omniglot experiment](Omniglot.py) | Model configuration, training loop, loss, and accuracy summaries |
| [Episode generator](MANN/Utils/Generator.py) | Sampling character classes and assembling shuffled examples |
| [Image utilities](MANN/Utils/Images.py) | Loading, transforming, and resizing character images |
| [Accuracy metric](MANN/Utils/Metrics.py) | Accuracy grouped by occurrence within an episode |
| [Additional examples](Examples/) | The original example code |

## Historical environment and data

The last documented compatibility update targeted **TensorFlow 1.x**. The scripts use Python 2 syntax and legacy SciPy image APIs. There is no pinned dependency environment in this repository, and compatibility with current Python, TensorFlow, and SciPy releases has not been verified.

The benchmark dataset is [Omniglot](https://github.com/brendenlake/omniglot). Follow the [dataset placement notes](data/omniglot/README.md) before inspecting or adapting the experiment. The generator expects alphabet directories directly inside `data/omniglot/`, with character directories beneath them. Dataset files are obtained separately.

This repository preserves an implementation and experiment code. It does not document a verified reproduction of the paper's benchmark results.

## Original implementation scope

Completed components include image handling, accuracy metrics, cosine similarity, the LSTM controller and memory unit, batch generation, and Omniglot experiment code.

The original roadmap also listed autoencoder-based unsupervised feature learning and cattle/newborn recognition. Those remained unfinished items.

## Paper and license

Adam Santoro, Sergey Bartunov, Matthew Botvinick, Daan Wierstra, and Timothy Lillicrap. *One-shot Learning with Memory-Augmented Neural Networks* (2016). [Read the paper on arXiv](https://arxiv.org/abs/1605.06065).

Code is available under the [MIT License](LICENSE). The paper and dataset retain their own attribution and terms.
