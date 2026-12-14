"""Gradient checking with centered finite differences.

    dJ/dtheta_i ~= (J(theta + eps e_i) - J(theta - eps e_i)) / (2 eps)

eps = 1e-5, not 1e-7: float64 round-off in J(+)-J(-) is ~1e-16/eps, which at
1e-7 is ~1e-9 absolute and can push the relative error past 1e-7 when a gradient
is small. Truncation error is O(eps^2) ~ 1e-10, so 1e-5 balances the two.

Run:  python src/grad_check.py
"""

import numpy as np

from layers import linear_forward, linear_backward, softmax_cross_entropy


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


if __name__ == "__main__":
    TOL = 1e-7
    errors = grad_check(n_x=5, n_y=3, m=4)
    worst = max(errors.values())
    status = "PASS" if worst < TOL else "FAIL"
    print(f"{status}: worst relative error {worst:.3e} (tol {TOL:.0e})")
    raise SystemExit(0 if worst < TOL else 1)
