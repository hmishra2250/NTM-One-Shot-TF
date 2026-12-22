"""Train a MANN on Omniglot and test it on alphabets it has never seen.

    python Omniglot.py                      # train, then evaluate
    python Omniglot.py --steps 0 --resume   # only evaluate the saved model

See data/omniglot/README.md for the dataset.
"""

import argparse
import time

import numpy as np
import tensorflow as tf

from MANN.Model import MANN
from MANN.Utils.Generator import OmniglotGenerator
from MANN.Utils.Metrics import accuracy_by_instance

INPUT_SIZE = 20 * 20


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--train-data", default="data/omniglot/images_background")
    parser.add_argument("--test-data", default="data/omniglot/images_evaluation")
    parser.add_argument("--steps", type=int, default=20000, help="training steps, one batch each")
    parser.add_argument("--batch-size", type=int, default=16, help="episodes per batch")
    parser.add_argument("--classes", type=int, default=5, help="characters per episode")
    parser.add_argument("--samples", type=int, default=10, help="drawings per character")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--max-rotation", type=float, default=0., help="augmentation, degrees")
    parser.add_argument("--max-shift", type=float, default=0., help="augmentation, pixels")
    parser.add_argument("--test-batches", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=500)
    parser.add_argument("--checkpoints", default="checkpoints")
    parser.add_argument("--resume", action="store_true", help="start from the latest checkpoint")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def evaluate(model, generator, nb_batches):
    """Mean accuracy by instance. No weights change: all learning is in the memory."""
    @tf.function
    def predict(images, labels):
        return tf.argmax(model(images, labels), axis=2)

    return np.mean([
        accuracy_by_instance(predict(images, labels), labels,
                             generator.nb_class, generator.nb_samples_per_class)
        for _, (images, labels) in zip(range(nb_batches), generator)], axis=0)


def report(title, accuracy):
    print(title)
    print("  instance  " + "".join("%7d" % (i + 1) for i in range(len(accuracy))))
    print("  accuracy  " + "".join("%6.1f%%" % (100 * a) for a in accuracy), flush=True)


def main():
    args = parse_args()
    tf.keras.utils.set_random_seed(args.seed)

    episode = dict(batch_size=args.batch_size, nb_class=args.classes,
                   nb_samples_per_class=args.samples)
    train = OmniglotGenerator(args.train_data, max_rotation=args.max_rotation,
                              max_shift=args.max_shift, seed=args.seed, **episode)
    test = OmniglotGenerator(args.test_data, seed=args.seed + 1, **episode)

    model = MANN(input_size=INPUT_SIZE, nb_class=args.classes)
    optimizer = tf.keras.optimizers.Adam(args.learning_rate)
    optimizer.build(model.trainable_variables)
    checkpoint = tf.train.Checkpoint(model=model, optimizer=optimizer)
    manager = tf.train.CheckpointManager(checkpoint, args.checkpoints, max_to_keep=1)
    if args.resume:
        if not manager.latest_checkpoint:
            raise SystemExit("No checkpoint in %r to resume from." % args.checkpoints)
        checkpoint.restore(manager.latest_checkpoint)

    @tf.function
    def train_step(images, labels):
        with tf.GradientTape() as tape:
            logits = model(images, labels)
            loss = tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(labels, logits))
        gradients = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        return loss, accuracy_by_instance(tf.argmax(logits, axis=2), labels,
                                          args.classes, args.samples)

    losses, accuracies, start = [], [], time.time()
    for step, (images, labels) in zip(range(1, args.steps + 1), train):
        loss, accuracy = train_step(images, labels)
        losses.append(loss)
        accuracies.append(accuracy)
        if step % args.log_every == 0 or step == args.steps:
            report("step %d  loss %.3f  %.0fs" % (step, np.mean(losses), time.time() - start),
                   np.mean(accuracies, axis=0))
            losses, accuracies = [], []
            manager.save()

    report("Test on %d unseen characters" % len(test.characters),
           evaluate(model, test, args.test_batches))


if __name__ == "__main__":
    main()
