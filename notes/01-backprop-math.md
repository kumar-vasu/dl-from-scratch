$n_{x}$ :-> number of input parameters
$n_{y}$ :-> number of output parameters
$m$ :-> number of examples

X = $(n_{x}, m)$
Y = $(n_{y}, m)$

z = $mx + b$

$(n_{l}, m) = (n_{l}, n_{l-1})(n_{l-1}, m) + (n_{l}, 1)$

y = $\sigma(z)$ # where $\sigma$ is softmax activation function

$\sigma(x) = \frac{e^{Z_i}}{\sum_{j=1}^{n_y} e^{Z_j}}$

## Linear layer

**Convention.** The cost is the mean over the batch, $J = \frac{1}{m}\sum_{i=1}^{m} \mathcal{L}^{(i)}$.
$dZ^{[l]}$ is the matrix whose column $i$ is $\partial \mathcal{L}^{(i)} / \partial z^{[l](i)}$ (no $\frac{1}{m}$ in it).
The $\frac{1}{m}$ only shows up when we sum over the batch, which happens for the parameters $W, b$ (they are shared by every example) and not for $A$ (each column belongs to one example).

**Forward**

$Z^{[l]} = W^{[l]} A^{[l-1]} + b^{[l]}$

| term | shape |
|---|---|
| $Z^{[l]}$, $dZ^{[l]}$ | $(n_l, m)$ |
| $W^{[l]}$, $dW^{[l]}$ | $(n_l, n_{l-1})$ |
| $A^{[l-1]}$, $dA^{[l-1]}$ | $(n_{l-1}, m)$ |
| $b^{[l]}$, $db^{[l]}$ | $(n_l, 1)$, broadcast across the $m$ columns |

Rule: a gradient always has the same shape as the thing it is taken with respect to. Use this to check every result.

Elementwise, with $j$ = output unit, $p$ = input unit, $k$ = example:

$Z_{jk} = \sum_{p} W_{jp} A_{pk} + b_j$

so

$\frac{\partial Z_{jk}}{\partial W_{jp}} = A_{pk}, \qquad \frac{\partial Z_{jk}}{\partial b_j} = 1, \qquad \frac{\partial Z_{jk}}{\partial A_{pk}} = W_{jp}$

**$dW^{[l]}$**: $W_{jp}$ touches $Z_{jk}$ for every example $k$, so sum over $k$:

$dW_{jp} = \frac{\partial J}{\partial W_{jp}} = \frac{1}{m}\sum_{k=1}^{m} dZ_{jk}\, A_{pk} = \frac{1}{m}\left(dZ\, A^{T}\right)_{jp}$

$dW^{[l]} = \frac{1}{m}\, dZ^{[l]} A^{[l-1]T}$

Shapes: $(n_l, m)(m, n_{l-1}) = (n_l, n_{l-1})$, which matches $W^{[l]}$.

**$db^{[l]}$**: $b_j$ is added to every column, so sum over $k$:

$db_j = \frac{1}{m}\sum_{k=1}^{m} dZ_{jk}$

$db^{[l]} = \frac{1}{m}\sum_{k=1}^{m} dZ^{[l]}_{:,k}$ → `db = (1/m) * np.sum(dZ, axis=1, keepdims=True)`

Shape: $(n_l, 1)$, which matches $b^{[l]}$. (`keepdims=True` keeps it $(n_l,1)$ instead of $(n_l,)$.)

**$dA^{[l-1]}$**: $A_{pk}$ only affects column $k$ of $Z$, but it affects every output unit $j$, so sum over $j$:

$dA_{pk} = \sum_{j=1}^{n_l} W_{jp}\, dZ_{jk} = \left(W^{T} dZ\right)_{pk}$

$dA^{[l-1]} = W^{[l]T} dZ^{[l]}$

Shapes: $(n_{l-1}, n_l)(n_l, m) = (n_{l-1}, m)$, which matches $A^{[l-1]}$. There is no $\frac{1}{m}$, because nothing is summed over the batch.

**Into the previous layer** (elementwise activation $g$):

$dZ^{[l-1]} = dA^{[l-1]} \odot g'^{[l-1]}(Z^{[l-1]})$, shape $(n_{l-1}, m)$

Softmax is **not** elementwise: each output depends on every input. So it needs the full Jacobian below, not a $\odot g'$.


## Softmax Jacobian

Take a single example: $z \in \mathbb{R}^{n_y}$, $S = \sum_{j=1}^{n_y} e^{z_j}$, $a_i = \frac{e^{z_i}}{S}$.

We want $\frac{\partial a_i}{\partial z_k}$ for every pair $(i, k)$. Use the quotient rule with
numerator $u = e^{z_i}$, where $\frac{\partial u}{\partial z_k} = e^{z_i}\,\delta_{ik}$,
denominator $S$, where $\frac{\partial S}{\partial z_k} = e^{z_k}$.

$\frac{\partial a_i}{\partial z_k} = \frac{e^{z_i}\delta_{ik}\, S - e^{z_i}\, e^{z_k}}{S^2} = \frac{e^{z_i}}{S}\delta_{ik} - \frac{e^{z_i}}{S}\cdot\frac{e^{z_k}}{S}$

$\boxed{\frac{\partial a_i}{\partial z_k} = a_i(\delta_{ik} - a_k)}$

- diagonal ($i = k$): $a_i(1 - a_i)$, the same form as the sigmoid derivative
- off-diagonal ($i \ne k$): $-a_i a_k$

In matrix form, $J$ has shape $(n_y, n_y)$:

$J = \frac{\partial a}{\partial z} = \mathrm{diag}(a) - a\,a^{T}$

For $n_y = 3$:

$J = \begin{bmatrix} a_1(1-a_1) & -a_1a_2 & -a_1a_3 \\ -a_2a_1 & a_2(1-a_2) & -a_2a_3 \\ -a_3a_1 & -a_3a_2 & a_3(1-a_3) \end{bmatrix}$

Properties:
- **Symmetric**, so $J^T = J$.
- **Every row and column sums to 0**, because $\sum_i a_i(\delta_{ik} - a_k) = a_k - a_k\sum_i a_i = 0$. This follows from $\sum a = 1$: adding a constant to every $z_i$ doesn't change $a$.
- **Singular**: it has rank $\le n_y - 1$, and the vector of ones is in its null space.

**Backward through softmax (alone).** Given upstream $da = \partial\mathcal{L}/\partial a$, shape $(n_y, 1)$:

$dz_k = \sum_{i} \frac{\partial \mathcal{L}}{\partial a_i}\frac{\partial a_i}{\partial z_k} = \sum_i da_i\, a_i(\delta_{ik} - a_k) = a_k\, da_k - a_k\sum_i a_i\, da_i$

$dz = J^{T} da = a \odot \left(da - (a^{T} da)\right)$

For the whole batch you don't need to build $m$ separate $(n_y, n_y)$ Jacobians:

`dZ = A * (dA - np.sum(A * dA, axis=0, keepdims=True))`, shape $(n_y, m)$

**Numerical stability.** $e^{z}$ overflows for large $z$. Since softmax is shift-invariant, compute it with $z - \max(z)$ instead:
`e = np.exp(Z - Z.max(axis=0, keepdims=True)); A = e / e.sum(axis=0, keepdims=True)`


## Softmax + Cross-Entropy → $dZ = A - Y$

**Loss (one example).** $y$ is one-hot, or more generally any distribution with $\sum_i y_i = 1$:

$\mathcal{L} = -\sum_{i=1}^{n_y} y_i \log a_i$

**Cost (batch).**

$J = -\frac{1}{m}\sum_{k=1}^{m}\sum_{i=1}^{n_y} Y_{ik}\log A_{ik}$

**Step 1: gradient w.r.t. $a$.**

$\frac{\partial \mathcal{L}}{\partial a_i} = -\frac{y_i}{a_i}$

**Step 2: chain rule through the softmax Jacobian.**

$\frac{\partial \mathcal{L}}{\partial z_k} = \sum_{i=1}^{n_y} \frac{\partial \mathcal{L}}{\partial a_i}\,\frac{\partial a_i}{\partial z_k} = \sum_{i} \left(-\frac{y_i}{a_i}\right) a_i(\delta_{ik} - a_k)$

**Step 3: the $a_i$ cancels.**

$= -\sum_i y_i(\delta_{ik} - a_k) = -\sum_i y_i\delta_{ik} + a_k\sum_i y_i$

**Step 4: simplify.** $\sum_i y_i\,\delta_{ik} = y_k$ (the delta picks out $i = k$), and $\sum_i y_i = 1$:

$= -y_k + a_k \cdot 1$

$\boxed{\frac{\partial \mathcal{L}}{\partial z_k} = a_k - y_k} \quad\Longrightarrow\quad dz = a - y$

**Step 5: stack the examples as columns.**

$dZ^{[L]} = A^{[L]} - Y$, shape $(n_y, m)$

(There is no $\frac{1}{m}$ here, following the convention above. It enters in $dW$ and $db$.)

**Step 6: feed it into the linear-layer formulas.**

$dW^{[L]} = \frac{1}{m}(A^{[L]} - Y)\,A^{[L-1]T}$, shape $(n_y, n_{L-1})$

$db^{[L]} = \frac{1}{m}\sum_{k}(A^{[L]} - Y)_{:,k}$, shape $(n_y, 1)$

$dA^{[L-1]} = W^{[L]T}(A^{[L]} - Y)$, shape $(n_{L-1}, m)$

**Sanity check with numbers.** $z = [2, 1, 0]$, $y = [1, 0, 0]$:
$e^{z} = [7.389,\ 2.718,\ 1.000]$, $S = 11.107$
$a = [0.665,\ 0.245,\ 0.090]$
$dz = a - y = [-0.335,\ 0.245,\ 0.090]$, which sums to $0$ as the row-sum property says it should.
This pushes $z_1$ (the correct class) up and the others down.

**Why fuse softmax and CE in code:**
- Unfused, you compute $-y_i/a_i$. If $a_i$ underflows to 0 you get `inf`/`nan`. The fused gradient $a - y$ never divides.
- For the loss itself, use log-softmax: $\log a_i = z_i - \log\sum_j e^{z_j}$. Compute it with the max-shift (logsumexp) so you never take $\log(0)$.

**Verify with a gradient check:** $\frac{J(\theta+\epsilon) - J(\theta-\epsilon)}{2\epsilon}$ with $\epsilon \approx 10^{-7}$ should match the analytic gradient to a relative error of about $10^{-7}$.
