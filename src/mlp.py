# [ ] In src/mlp.py, write init_params(): small random $W$, zero $b$
# [ ] Write forward(X, Y, params) using your existing layer functions, returning the loss and a cache
import numpy as np
from layers import linear_forward, linear_backward, softmax, relu, relu_backward, softmax_cross_entropy


def init_params(layer_dims, seed=0):
    """Initialize parameters for a fully-connected net.

    Args:
        layer_dims: list of layer sizes, including input and output
        seed: random seed


    return W, b for each layer in a dict, e.g. {"W1": W1, "b1": b1, "W2": W2, "b2": b2, ...}
    """
    params = {}
    rng = np.random.default_rng(seed)
    for l in range(len(layer_dims) -1):
        n_l = layer_dims[l+1]
        n_prev = layer_dims[l]
        params[f"W{l+1}"] = rng.standard_normal((n_l, n_prev)) * 0.01
        params[f"b{l+1}"] = np.zeros((n_l, 1))
    return params

def forward(X, Y, params):
    """Forward pass through a fully-connected net with ReLU and softmax.

    Args:
        X: (n_x, m) input data
        Y: (n_y, m) one-hot labels
        params: dict of parameters from init_params()

    Returns:
        J: scalar loss
        cache: list of caches for each layer, needed by backward()
    """
    A = X
    cache = []
    L = len(params) // 2  # number of layers
    for l in range(1, L):
        W = params[f"W{l}"]
        b = params[f"b{l}"]
        Z, linear_cache = linear_forward(A, W, b)
        A = relu(Z)
        cache.append((linear_cache, Z, A))
    # Last layer (softmax)
    W = params[f"W{L}"]
    b = params[f"b{L}"]
    Z, linear_cache = linear_forward(A, W, b)
    A_L = softmax(Z)
    cache.append((linear_cache, Z, A_L))
    # Compute loss
    J, dZ = softmax_cross_entropy(Z, Y)
    return J, cache, dZ

# [ ] Start from dZ and loop from layer $L$ down to 1
# [ ] Reuse linear_backward and relu_backward
# [ ] No $\frac{1}{m}$, and no ReLU step at the output layer
# [ ] Return a dict (dW1, db1, ...) and assert that each shape matches its parameter
def backward(dZ, cache):
    """Backward pass through a fully-connected net with ReLU and softmax.

    Args:
        dZ: (n_y, m) gradient of loss w.r.t. logits Z_L
        cache: list of caches from forward()

    Returns:
        grads: dict of gradients for each parameter, e.g. {"dW1": dW1, "db1": db1, ...}
    """
    grads = {}
    L = len(cache)
    dA = None
    for l in reversed(range(L)):
        linear_cache, Z, A = cache[l]
        if l == L - 1:
            # Last layer (softmax)
            dA_prev, dW, db = linear_backward(dZ, linear_cache)
        else:
            # Hidden layers (ReLU)
            dZ = relu_backward(dA, Z)
            dA_prev, dW, db = linear_backward(dZ, linear_cache)
        grads[f"dW{l+1}"] = dW
        grads[f"db{l+1}"] = db
        dA = dA_prev
    # assert that each gradient shape matches its parameter shape
    for l in range(L):
        assert grads[f"dW{l+1}"].shape == cache[l][0][1].shape  # W shape
        assert grads[f"db{l+1}"].shape == cache[l][0][2].shape  # b shape
    return grads

def update_params(params, grads, lr):
    """Update parameters using gradient descent.

    Args:
        params: dict of parameters from init_params()
        grads: dict of gradients from backward()
        lr: learning rate

    Returns:
        params: updated parameters
    """
    L = len(params) // 2
    for l in range(1, L + 1):
        params[f"W{l}"] -= lr * grads[f"dW{l}"]
        params[f"b{l}"] -= lr * grads[f"db{l}"]
    return params


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    m = 64
    X = rng.standard_normal((784, m))
    Y = np.eye(10)[rng.integers(0, 10, m)].T
    J, _, _ = forward(X, Y, init_params([784, 128, 10]))
    backward(np.random.standard_normal((10, m)), forward(X, Y, init_params([784, 128, 10]))[1])
    print(J)

