"""Gradient checking with centered finite differences.

    dJ/dtheta_i ~= (J(theta + eps e_i) - J(theta - eps e_i)) / (2 eps)

eps = 1e-5, not 1e-7: float64 round-off in J(+)-J(-) is ~1e-16/eps, which at
1e-7 is ~1e-9 absolute and can push the relative error past 1e-7 when a gradient
is small. Truncation error is O(eps^2) ~ 1e-10, so 1e-5 balances the two.

Run:  python src/grad_check.py
"""

import numpy as np

from layers import (
    linear_forward,
    linear_backward,
    relu,
    relu_backward,
    softmax_cross_entropy,
)

from mlp import (
    forward,
    backward,
    init_params
)


def numerical_grad(cost_fn, theta, eps=1e-5):
    """Centered-difference gradient of cost_fn() w.r.t. the array theta.

    theta is perturbed in place, one entry at a time, and restored after.
    cost_fn takes no arguments and must read theta (it closes over it).
    """
    grad = np.zeros_like(theta)
    it = np.nditer(theta, flags=["multi_index"])
    for _ in it:
        idx = it.multi_index
        original = theta[idx]

        theta[idx] = original + eps
        J_plus = cost_fn()
        theta[idx] = original - eps
        J_minus = cost_fn()
        theta[idx] = original

        grad[idx] = (J_plus - J_minus) / (2 * eps)
    return grad


def relative_error(analytic, numeric):
    """||a - n|| / (||a|| + ||n||), the usual grad-check metric."""
    if isinstance(numeric, list):
        out = []
        for a, n in zip(analytic, numeric):
            num = np.linalg.norm(a - n)
            den = np.linalg.norm(a) + np.linalg.norm(n)
            out.append(num / den if den != 0 else 0)
        return out
    else:
        num = np.linalg.norm(analytic - numeric)
        den = np.linalg.norm(analytic) + np.linalg.norm(numeric)
    return 0.0 if den == 0 else num / den


def grad_check(n_x=5, n_y=3, m=4, eps=1e-5, seed=0, verbose=True):
    """Check linear_backward + softmax_cross_entropy on random inputs.

    Model: Z = W X + b, J = softmax_cross_entropy(Z, Y).
    Returns {name: relative_error} for W, b, X.
    """
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_x, m))
    W = rng.standard_normal((n_y, n_x))
    b = rng.standard_normal((n_y, 1))
    Y = np.eye(n_y)[:, rng.integers(0, n_y, size=m)]  # one-hot columns

    def cost():
        Z, _ = linear_forward(X, W, b)
        J, _ = softmax_cross_entropy(Z, Y)
        return J

    # Analytic gradients
    Z, cache = linear_forward(X, W, b)
    _, dZ = softmax_cross_entropy(Z, Y)
    dX, dW, db = linear_backward(dZ, cache)

    # dW, db already include 1/m, so they are dJ/dW, dJ/db.
    # dX is per-example (no 1/m), so dJ/dX = dX / m.
    analytic = {"W": dW, "b": db, "X": dX / m}
    params = {"W": W, "b": b, "X": X}

    errors = {}
    for name, theta in params.items():
        numeric = numerical_grad(cost, theta, eps)
        errors[name] = relative_error(analytic[name], numeric)
        if verbose:
            print(f"d{name:<2} shape={str(theta.shape):<8} rel_err={errors[name]:.3e}")
    return errors


# def grad_check_relu(n_x=5, n_h=4, n_y=3, m=4, eps=1e-5, seed=0, verbose=True):
#     """Check relu_backward inside a 2-layer net.

#     Model: Z1 = W1 X + b1, A1 = relu(Z1), Z2 = W2 A1 + b2,
#            J = softmax_cross_entropy(Z2, Y).
#     Returns {name: relative_error} for W1, b1, W2, b2, X.

#     ReLU has a kink at 0. If some Z1 entry is within ~eps of 0, a perturbation
#     can cross it and the finite difference is meaningless there, so we warn.
#     """
#     rng = np.random.default_rng(seed)
#     X = rng.standard_normal((n_x, m))
#     W1 = rng.standard_normal((n_h, n_x))
#     b1 = rng.standard_normal((n_h, 1))
#     W2 = rng.standard_normal((n_y, n_h))
#     b2 = rng.standard_normal((n_y, 1))
#     Y = np.eye(n_y)[:, rng.integers(0, n_y, size=m)]

#     def cost():
#         Z1, _ = linear_forward(X, W1, b1)
#         Z2, _ = linear_forward(relu(Z1), W2, b2)
#         J, _ = softmax_cross_entropy(Z2, Y)
#         return J

#     # Analytic gradients
#     Z1, cache1 = linear_forward(X, W1, b1)
#     A1 = relu(Z1)
#     Z2, cache2 = linear_forward(A1, W2, b2)
#     _, dZ2 = softmax_cross_entropy(Z2, Y)
#     dA1, dW2, db2 = linear_backward(dZ2, cache2)
#     dZ1 = relu_backward(dA1, Z1)
#     dX, dW1, db1 = linear_backward(dZ1, cache1)

#     min_abs_z1 = np.abs(Z1).min()
#     if verbose:
#         print(f"min |Z1| = {min_abs_z1:.3e}, active units = {(Z1 > 0).sum()}/{Z1.size}")
#     if min_abs_z1 < 100 * eps:
#         print("WARNING: a Z1 entry is near the ReLU kink; results may be unreliable")

#     analytic = {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2, "X": dX / m}
#     params = {"W1": W1, "b1": b1, "W2": W2, "b2": b2, "X": X}

#     errors = {}
#     for name, theta in params.items():
#         numeric = numerical_grad(cost, theta, eps)
#         errors[name] = relative_error(analytic[name], numeric)
#         if verbose:
#             print(f"d{name:<2} shape={str(theta.shape):<8} rel_err={errors[name]:.3e}")
#     return errors

def grad_check_relu(shape=(4, 5), eps=1e-5, seed=0, verbose=True):
    # [ ] In a new file (e.g. scratch/relu_gradcheck.py), import your own relu and relu_backward from src/layers.py
    Z = np.random.default_rng(seed).standard_normal(shape)
    G = np.random.default_rng(seed + 1).standard_normal(shape)
    # [ ] Make a random Z (e.g. shape 4×5) and a random upstream G of the same shape
    L = np.sum(relu(Z)*G)
    dz = relu_backward(G, Z)
    # [ ] Define a scalar loss L = Σ relu(Z) ⊙ G. Since ∂L/∂A = G, the analytic gradient is dZ = relu_backward(G, Z)
    # [ ] Get the numerical gradient with centered differences: perturb each entry of Z by ±ε (ε ≈ 1e-6), then compute (L⁺ − L⁻) / 2ε
    # L_plus = np.sum(relu(Z + eps)*G)
    # L_minus = np.sum(relu(Z - eps)*G)
    # [ ] Report the relative error ‖dZ − dZ_num‖ / (‖dZ‖ + ‖dZ_num‖). You're aiming for < 1e-7
    # [ ] Add one line on why you'd keep Z away from 0 here (hint: what happens to the finite difference at the kink?)
    # dZ_num = (L_plus - L_minus) / (2 * eps)

    dZ_num = np.zeros_like(Z)
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            original = Z[i, j]

            Z[i, j] = original + eps          # nudge only this one entry
            L_plus = np.sum(relu(Z) * G)

            Z[i, j] = original - eps
            L_minus = np.sum(relu(Z) * G)

            Z[i, j] = original                # put it back before the next entry

            dZ_num[i, j] = (L_plus - L_minus) / (2 * eps)

    rel_err = relative_error(dz, dZ_num)
    if verbose:
        print(f"relu_backward relative error: {rel_err:.3e}")

    # [ ] Return the relative error
    # at finited difference at the kink, the value can anything between 0 and 1, so the relative error can be arbitrarily large.
    return rel_err

def _report(title, errors, tol):
    worst = max(errors.values())
    status = "PASS" if worst < tol else "FAIL"
    print(f"{status} [{title}]: worst relative error {worst:.3e} (tol {tol:.0e})\n")
    return worst < tol

def grad_check_mlp(layersizes, num_examples, seed = 0):
    X = np.random.default_rng(seed).standard_normal((layersizes[0], num_examples))
    Y = np.eye(layersizes[-1])[np.random.default_rng(seed).integers(0, layersizes[-1], num_examples)].T
    params = init_params(layersizes)
    for l in range(len(layersizes) -1):
        params[f"W{l+1}"] *= 100
    J, cache, dZ = forward(X, Y, params)
    grads = backward(dZ, cache)

    # For every entry of every $W^{[l]}$ and $b^{[l]}$: nudge it by $+\epsilon$ and $-\epsilon$ (about $10^{-5}$), get the loss each time, take the centered difference, then restore the entry
    # Fix next: report one error per parameter instead of asserting per entry. Fill a dW_num array inside the loop, then compare it with dW once, using norms:
    # $$\frac{\lVert dW - dW_{num} \rVert}{\lVert dW \rVert + \lVert dW_{num} \rVert}$$
    # Print all four errors before asserting. At the moment it stops at the first failure, so you can't see whether only layer 1 is wrong. Check whether your relative_error already handles whole arrays.
    errors = {}
    for l in range(len(layersizes) - 1):
        W = params[f"W{l+1}"]
        b = params[f"b{l+1}"]
        dW = grads[f"dW{l+1}"]
        db = grads[f"db{l+1}"]

        dW_num = np.zeros_like(W)
        db_num = np.zeros_like(b)
        # Check W
        for i in range(W.shape[0]):
            for j in range(W.shape[1]):
                original = W[i, j]

                W[i, j] = original + 1e-5
                J_plus, _, _ = forward(X, Y, params)

                W[i, j] = original - 1e-5
                J_minus, _, _ = forward(X, Y, params)

                W[i, j] = original

                dW_num[i, j] = (J_plus - J_minus) / (2 * 1e-5)

        # Check b
        for i in range(b.shape[0]):
            original = b[i, 0]

            b[i, 0] = original + 1e-5
            J_plus, _, _ = forward(X, Y, params)

            b[i, 0] = original - 1e-5
            J_minus, _, _ = forward(X, Y, params)

            b[i, 0] = original

            db_num[i, 0] = (J_plus - J_minus) / (2 * 1e-5)

        # Compare whole arrays once: one relative error per parameter
        errors[f"W{l+1}"] = relative_error(dW, dW_num)
        errors[f"b{l+1}"] = relative_error(db, db_num)
        print(f"Layer {l+1}: rel_err_W={errors[f'W{l+1}']:.3e}, rel_err_b={errors[f'b{l+1}']:.3e}")

    # Assert only after every layer is printed, so one failure doesn't hide the rest
    failed = [name for name, err in errors.items() if err >= 1e-7]
    assert not failed, f"Gradient check failed for: {failed}"
    return errors


if __name__ == "__main__":
    TOL = 1e-7
    print("== linear + softmax-CE ==")
    ok1 = _report("linear", grad_check(n_x=5, n_y=3, m=4), TOL)
    print("running grad check for relu_backward...")
    ok2 = _report("relu", {"Z": grad_check_relu(shape=(4, 5))}, TOL)
    print("running grad check on tiny net")
    grad_check_mlp([5,4,3], 4)
    raise SystemExit(0 if ok1 and ok2 else 1)
