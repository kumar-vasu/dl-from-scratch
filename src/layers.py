"""Layers in Andrew Ng notation: examples are columns.

Shapes (layer l, batch of m):
    A_prev : (n_{l-1}, m)
    W      : (n_l, n_{l-1})
    b      : (n_l, 1)
    Z      : (n_l, m)

Convention (see notes/01-backprop-math.md):
    J = (1/m) * sum_i L^(i)
    dZ, dA hold per-example gradients dL^(i)/dz^(i) (no 1/m).
    The 1/m enters only in dW and db, the parameters shared across the batch.
    So dW, db are exactly dJ/dW, dJ/db, while dJ/dZ = dZ / m and dJ/dA = dA / m.
"""

import numpy as np


def linear_forward(A_prev, W, b):
    """Z = W A_prev + b.

    Returns:
        Z: (n_l, m)
        cache: (A_prev, W, b), needed by linear_backward
    """
    Z = W @ A_prev + b
    cache = (A_prev, W, b)
    return Z, cache


def linear_backward(dZ, cache):
    """Backprop through Z = W A_prev + b.

    Args:
        dZ: (n_l, m), per-example upstream gradient
        cache: (A_prev, W, b) from linear_forward

    Returns:
        dA_prev: (n_{l-1}, m) = W^T dZ           (per-example, no 1/m)
        dW:      (n_l, n_{l-1}) = (1/m) dZ A_prev^T
        db:      (n_l, 1) = (1/m) sum_k dZ[:, k]
    """
    A_prev, W, b = cache
    m = A_prev.shape[1]

    dW = (dZ @ A_prev.T) / m
    db = np.sum(dZ, axis=1, keepdims=True) / m
    dA_prev = W.T @ dZ

    assert dW.shape == W.shape
    assert db.shape == b.shape
    assert dA_prev.shape == A_prev.shape
    return dA_prev, dW, db


def softmax(Z):
    """Column-wise softmax with the max shift for numerical stability."""
    e = np.exp(Z - Z.max(axis=0, keepdims=True))
    return e / e.sum(axis=0, keepdims=True)

def relu(Z):
    """Column-wise ReLU."""
    return np.maximum(Z, 0)

def relu_backward(dA, Z):
    """Backprop through ReLU.

    Args:
        dA: (n_l, m), per-example upstream gradient
        Z:  (n_l, m), pre-activation from forward pass

    Returns:
        dZ: (n_l, m), per-example downstream gradient
    """
    dZ = np.array(dA, copy=True)
    dZ[Z <= 0] = 0
    return dZ

def softmax_cross_entropy(Z, Y):
    """Fused softmax + cross-entropy.

    Args:
        Z: (n_y, m) logits
        Y: (n_y, m) targets, each column sums to 1 (e.g. one-hot)

    Returns:
        loss: scalar cost J = -(1/m) sum_k sum_i Y_ik log A_ik
        dZ:   (n_y, m) = A - Y, per-example (no 1/m)
    """
    m = Z.shape[1]

    # log-softmax via logsumexp: log A = Z - logsumexp(Z), never takes log(0)
    Z_shift = Z - Z.max(axis=0, keepdims=True)
    log_A = Z_shift - np.log(np.sum(np.exp(Z_shift), axis=0, keepdims=True))

    loss = -np.sum(Y * log_A) / m
    dZ = np.exp(log_A) - Y
    return loss, dZ
