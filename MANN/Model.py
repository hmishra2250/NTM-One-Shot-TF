"""Memory-Augmented Neural Network (MANN) for one-shot classification.

Implements the model of Santoro et al., "One-shot Learning with
Memory-Augmented Neural Networks" (2016), https://arxiv.org/abs/1605.06065.
Equation numbers in the comments refer to that paper.

An LSTM controller sees one image per time step, together with the label of the
*previous* image. To predict the current label it has to remember which label
went with which image, and it does so by reading from and writing to an external
memory matrix. The memory starts empty in every episode, so what the weights
learn is a strategy for using the memory, not the characters themselves.

Shapes used below:
    B  batch size (independent episodes)     N  memory slots
    T  time steps in an episode              W  width of one memory slot
    R  read heads                            H  controller size
"""

import collections

import tensorflow as tf

from .Utils.init import glorot_uniform
from .Utils.similarities import cosine_similarity

# Everything that is carried from one time step to the next.
State = collections.namedtuple("State", [
    "memory",         # M    (B, N, W)
    "cell",           # c    (B, H)     LSTM cell state
    "hidden",         # h    (B, H)     LSTM hidden state
    "read_vector",    # r    (B, R*W)   what the heads read, concatenated
    "read_weights",   # w^r  (B, R, N)  where each head read
    "usage",          # w^u  (B, N)     decayed record of reads and writes
])


class MANN(tf.Module):

    def __init__(self, input_size=20 * 20, nb_class=5, memory_shape=(128, 40),
                 controller_size=200, nb_reads=4, usage_decay=0.99, name=None):
        super().__init__(name=name)
        self.nb_class = nb_class
        self.nb_slots, self.slot_width = memory_shape
        self.controller_size = controller_size
        self.nb_reads = nb_reads
        self.usage_decay = usage_decay

        read_size = nb_reads * self.slot_width

        # LSTM controller. The four gates share one matrix each, split in step().
        self.W_xh = tf.Variable(glorot_uniform((input_size + nb_class, 4 * controller_size)), name="W_xh")
        self.W_rh = tf.Variable(glorot_uniform((read_size, 4 * controller_size)), name="W_rh")
        self.W_hh = tf.Variable(glorot_uniform((controller_size, 4 * controller_size)), name="W_hh")
        self.b_h = tf.Variable(tf.zeros(4 * controller_size), name="b_h")

        # One key and one write gate per head.
        self.W_key = tf.Variable(glorot_uniform((controller_size, read_size)), name="W_key")
        self.b_key = tf.Variable(tf.zeros(read_size), name="b_key")
        self.W_sigma = tf.Variable(glorot_uniform((controller_size, nb_reads)), name="W_sigma")
        self.b_sigma = tf.Variable(tf.zeros(nb_reads), name="b_sigma")

        # Output layer over [hidden state, read vector].
        self.W_o = tf.Variable(glorot_uniform((controller_size + read_size, nb_class)), name="W_o")
        self.b_o = tf.Variable(tf.zeros(nb_class), name="b_o")

    def initial_state(self, batch_size):
        """A blank memory. The heads start on slot 0, which also counts as used."""
        first_slot = tf.one_hot(0, self.nb_slots)
        return State(
            # Tiny but non-zero, so the cosine similarity has a direction.
            memory=tf.fill((batch_size, self.nb_slots, self.slot_width), 1e-6),
            cell=tf.zeros((batch_size, self.controller_size)),
            hidden=tf.zeros((batch_size, self.controller_size)),
            read_vector=tf.zeros((batch_size, self.nb_reads * self.slot_width)),
            read_weights=tf.tile(first_slot[None, None], (batch_size, self.nb_reads, 1)),
            usage=tf.tile(first_slot[None], (batch_size, 1)),
        )

    def least_used_slots(self, usage):
        """One-hot weights w^lu, (B, R, N): head r gets the r-th least-used slot (eq. 21).

        top_k returns the *largest* values, so the usage is negated. The 2017
        version missed the minus sign and wrote over the most-used slots, which
        erased exactly the memories the network was relying on.
        """
        _, slots = tf.math.top_k(-usage, k=self.nb_reads)
        return tf.one_hot(slots, self.nb_slots)

    def step(self, state, x):
        """Advance every episode by one time step. x: (B, input_size + nb_class)."""
        batch_size = tf.shape(x)[0]

        # --- Controller: an LSTM that also sees the last read vector (eq. 9-15) ---
        gates = (tf.matmul(x, self.W_xh) + tf.matmul(state.read_vector, self.W_rh)
                 + tf.matmul(state.hidden, self.W_hh) + self.b_h)
        forget, write, output, candidate = tf.split(gates, 4, axis=1)
        cell = tf.sigmoid(forget) * state.cell + tf.sigmoid(write) * tf.tanh(candidate)
        hidden = tf.sigmoid(output) * tf.tanh(cell)

        # The key is both what a head looks for and what it writes.
        key = tf.tanh(tf.matmul(hidden, self.W_key) + self.b_key)
        key = tf.reshape(key, (batch_size, self.nb_reads, self.slot_width))
        sigma = tf.sigmoid(tf.matmul(hidden, self.W_sigma) + self.b_sigma)[..., None]

        # --- Write: least recently used access (eq. 21-23) ---
        # Each head blends two choices: update the slot it just read (sigma -> 1),
        # or store something new in a slot nobody needs (sigma -> 0).
        least_used = self.least_used_slots(state.usage)
        write_weights = sigma * state.read_weights + (1. - sigma) * least_used

        # Blank the single least-used slot, then add the keys.
        keep = 1. - least_used[:, 0, :, None]
        memory = state.memory * keep + tf.matmul(write_weights, key, transpose_a=True)

        # --- Read: soft attention by cosine similarity (eq. 2-4) ---
        read_weights = tf.nn.softmax(cosine_similarity(key, memory))
        read_vector = tf.reshape(tf.matmul(read_weights, memory),
                                 (batch_size, self.nb_reads * self.slot_width))

        # --- Usage: old usage fades, this step's reads and writes add to it (eq. 20) ---
        usage = (self.usage_decay * state.usage
                 + tf.reduce_sum(read_weights, axis=1)
                 + tf.reduce_sum(write_weights, axis=1))

        return State(memory, cell, hidden, read_vector, read_weights, usage)

    def __call__(self, images, labels):
        """Run whole episodes.

        images: (B, T, input_size) floats.  labels: (B, T) ints.
        Returns logits (B, T, nb_class). Apply softmax once, either in the loss
        or to get probabilities, never both.
        """
        # Shift the labels right by one step: at time t the network is told the
        # answer for t-1. Without the shift it could simply copy its input.
        one_hot = tf.one_hot(labels, self.nb_class)
        previous = tf.concat([tf.zeros_like(one_hot[:, :1]), one_hot[:, :-1]], axis=1)
        inputs = tf.concat([images, previous], axis=2)

        states = tf.scan(self.step, tf.transpose(inputs, (1, 0, 2)),
                         initializer=self.initial_state(tf.shape(images)[0]))

        # Predict from the hidden state together with what was read (eq. 16).
        features = tf.concat([states.hidden, states.read_vector], axis=2)
        logits = tf.tensordot(features, self.W_o, axes=1) + self.b_o
        return tf.transpose(logits, (1, 0, 2))
