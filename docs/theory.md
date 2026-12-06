# Theory and proofs

The Neptune paper studies how to fuse a producer reduction whose result is used inside a consumer reduction. [Neptune, sections 3 and 4](https://arxiv.org/html/2510.08726v2#S3)


Frameworks often use a more efficient online algorithm for common operations like softmax.

```rust
let y = burn::tensor::activation::softmax(x, 1);
```

The straightforward implementation makes three passes over each row.

```python
for i in range(M):
    m = -inf
    for j in range(N):    # Loop 1 (producer reduction): find the row maximum m.
        m = max(m, x[i, j])

    s = 0.0
    for j in range(N):    # Loop 2 (consumer reduction): sum exponentials using the final m.
        s += exp(x[i, j] - m)

    for j in range(N):    # Loop 3 (postprocessing map): normalize and write the output.
        out[i, j] = exp(x[i, j] - m) / s
```

Online softmax combines the first two passes.

```python
for i in range(M):
    m, s = -inf, 0.0
    for j in range(N):    # Pass 1: update the running maximum and sum of exponentials.
        c = x[i, j]
        m_next = max(m, c)
        s = s * exp(m - m_next) + exp(c - m_next)
        m = m_next

    for j in range(N):    # Pass 2: normalize and write the output.
        out[i, j] = exp(x[i, j] - m) / s
```

When the maximum increases from `m` to `m_next`, every previous exponent decreases by the same amount. We can factor that change out of the sum. We multiply the running sum `s` by `exp(m - m_next)` and then add the current term. This multiplication repairs the sum for the new maximum.

Neptune gives the compiler a way to derive this repair term automatically, so it can fuse other reductions with similar dependencies.

## Break-and-Repair in Neptune

We use the notation and derivation from the original paper.

### Notation

1. **Affine access function.** $\phi(\mathbf{i})$ maps the iteration vector $\mathbf{i}$ to the coordinates of the tensor element $X[\phi(\mathbf{i})]$.
2. **Loop nest.** $\text{nest}(\mathbf{i} : \mathbf{n}) \lbrace s \rbrace$ denotes $K$ perfectly nested loops with lower bounds normalized to $0$ and upper bounds $\mathbf{n} = (n_1, \dots, n_K)$. In lexicographic order, the predecessor of $\mathbf{i}$ is $\text{prev}(\mathbf{i})$ and its successor is $\text{next}(\mathbf{i})$.
3. **Reduction loop nest.** We partition the axes into outer **map loops** $(\mathbf{i} : \mathbf{n})$ and inner **reduction loops** $(\mathbf{j} : \mathbf{m})$.

   ```math
   \text{rnest}(\mathbf{i} : \mathbf{n},\; \mathbf{j} : \mathbf{m}) \Bigl\{\; X[\phi(\mathbf{i})] = X[\phi(\mathbf{i})] \mathbin{\odot_f} \text{expr}(\mathbf{i}, \mathbf{j}) \;\Bigr\}
   ```

   The binary reduction operator $\odot_f$ is **associative**, so $(a \mathbin{\odot_f} b) \mathbin{\odot_f} c = a \mathbin{\odot_f} (b \mathbin{\odot_f} c)$. Examples include $+$, $\max$, $\min$, and $\times$.

4. **Explicit reduction.**

   ```math
   \mathcal{R}\bigl(f,\; 0 \preceq \mathbf{j} \preceq \mathbf{j}_0,\; g(\mathbf{i}, \mathbf{j})\bigr) \;:=\; g(\mathbf{i}, 0) \mathbin{\odot_f} g(\mathbf{i}, 1) \mathbin{\odot_f} \cdots \mathbin{\odot_f} g(\mathbf{i}, \mathbf{j}_0).
   ```

5. **Iteration tag.** $X[\phi(\mathbf{i})]^{\langle j \rangle}$ denotes the value in the reduction slot $X[\phi(\mathbf{i})]$ immediately after reduction iteration $j$.

### Problem statement

Consider a consumer reduction loop $L_t$. It reads the results of $N$ upstream **producer reductions**, $\mathbf{r}(\mathbf{i}) = (X_{r_1}[\phi_{r_1}(\mathbf{i})], \dots, X_{r_N}[\phi_{r_N}(\mathbf{i})]) \in \mathcal{X}^N$, indexed only by the map coordinates $\mathbf{i}$. It also reads $M$ **non-reduction inputs** $\mathbf{c}(\mathbf{i}, \mathbf{j}) \in \mathcal{X}^M$. [Neptune, Section 4.2, Equations 6–9](https://arxiv.org/html/2510.08726v2#S4.E6)

```math
\operatorname{rnest}(\mathbf{i}:\mathbf{n},\;\mathbf{j}:\mathbf{m})
\left\{
X_t[\phi_t(\mathbf{i})] = X_t[\phi_t(\mathbf{i})] \mathbin{\odot_f} g\bigl(\mathbf{r}(\mathbf{i}),\;\mathbf{c}(\mathbf{i},\mathbf{j})\bigr)
\right\}.
```

We seek a **reduction repair function** $h : \mathcal{X} \times \mathcal{X}^N \times \mathcal{X}^N \to \mathcal{X}$. Given a partial result $t$ computed under the old producer state $\mathbf{r}$, it returns the partial result for the new state $\mathbf{r}'$ without rereading $\mathbf{c}$. It suffices for $h$ to satisfy two algebraic axioms on its domain.

- **Axiom 1 (parameter substitution)**

  ```math
  h\bigl(g(\mathbf{r}, \mathbf{c}),\; \mathbf{r},\; \mathbf{r}'\bigr) = g(\mathbf{r}', \mathbf{c}), \qquad \forall \mathbf{r}, \mathbf{r}' \in \mathcal{X}^N,\; \mathbf{c} \in \mathcal{X}^M.
  ```

- **Axiom 2 (distributivity over $f$, or the monoid homomorphism property)**

  ```math
  h\bigl(x \mathbin{\odot_f} y,\; \mathbf{r},\; \mathbf{r}'\bigr) = h(x, \mathbf{r}, \mathbf{r}') \;\mathbin{\odot_f}\; h(y, \mathbf{r}, \mathbf{r}'), \qquad \forall x, y \in \mathcal{X},\; \mathbf{r}, \mathbf{r}' \in \mathcal{X}^N.
  ```

For a prefix $g(\mathbf{r}_0, \mathbf{c}_1) \mathbin{\odot_f} g(\mathbf{r}_0, \mathbf{c}_2)$, Axiom 2 distributes the repair over the two terms. Axiom 1 then replaces $\mathbf{r}_0$ with $\mathbf{r}_1$ in each term.

### Synthesizing a candidate repair function

1. **Use partial inversion to satisfy Axiom 1 (Equation 5 in the paper).**

   For a scalar input $c$, suppose we can invert $g(\mathbf{r}, c) = t$ with respect to $c$ to obtain $c = g_c^{-1}(\mathbf{r}, t)$. We then define

   ```math
   h(t, \mathbf{r}, \mathbf{r}') := g\bigl(\mathbf{r}',\; g_c^{-1}(\mathbf{r}, t)\bigr)
   ```

   This construction satisfies Axiom 1. For softmax, $f = +$ and $g(r, c) = \exp(c - r)$. Solving for the input gives $c = r + \ln t$, so $h(t, r, r') = \exp((r + \ln t) - r') = t \cdot \exp(r - r')$.

2. **Use Axiom 2 to reject invalid candidates.**

   Partial inversion alone does not guarantee distributivity. For $f = +$ and $g(r, c) = c + r$, inversion gives $h(t, r, r') = t - r + r'$. This candidate violates Axiom 2 whenever $r' \ne r$.

   ```math
   h(x + y, r, r') = x + y + (r' - r) \neq (x + r' - r) + (y + r' - r) = x + y + 2(r' - r).
   ```

   Without the iteration count $k$, the partial sum $t$ alone cannot tell us how many times to add $r' - r$.

3. **Change variables (Section 4.2 of the paper).**

   In many deep learning operators, we cannot recover $\mathbf{c}$ from the output. Examples include $g(r, c) = \exp(r - \operatorname{relu}^2(c))$ and the SoftCap attention term $g(m, (q, k, b)) = \exp(\tau \tanh(q \cdot k / \tau) + b - m)$. Since $\mathbf{c}$ stays fixed as $\mathbf{r} \to \mathbf{r}'$, we can replace a maximal subexpression that depends only on $c$ with a single symbol $C := g_c(\mathbf{c})$. This gives $g(\mathbf{r}, \mathbf{c}) \equiv g_0(\mathbf{r}, C)$. We then need only invert the outer function $g_0$ with respect to its second argument.

   ```math
   h(t, \mathbf{r}, \mathbf{r}') = g_0\bigl(\mathbf{r}',\; g_0^{-1}(\mathbf{r}, t)\bigr).
   ```

   > **Fast path for separable expressions.** Factoring $\exp(A + B) = \exp(A)\exp(B)$ can expose **multiplicative separability** for `Sum`. If $g_0(\mathbf{r}, C) = \alpha(\mathbf{r})\beta(C)$, the repair is $h = t \cdot \alpha(\mathbf{r}') / \alpha(\mathbf{r})$, provided $\alpha(\mathbf{r}) \ne 0$. For `Max` and `Min`, **additive separability** gives a similar shortcut. If $g_0(\mathbf{r}, C) = \alpha(\mathbf{r}) + \beta(C)$, the repair is $h = t - \alpha(\mathbf{r}) + \alpha(\mathbf{r}')$. Both cases avoid inverting $\beta(C)$.

### Lemma 4.3 (Tag Update Lemma)

Fix the outer map coordinates $\mathbf{i}$. Write $C_j := C[\phi_c(\mathbf{i}, j)]$, $X_r^{\langle j \rangle} := X_r[\phi_r(\mathbf{i})]^{\langle j \rangle}$, and $R_{j_0}^{\langle j_f \rangle} := \mathcal{R}(f, 0 \preceq j' \preceq j_0, g(X_r^{\langle j_f \rangle}, C_{j'}))$.

**Claim.** If $f$ is associative and $h$ satisfies Axioms 1 and 2, the following identity holds for every prefix $0 \preceq j_0$ and any two state tags $j_f, j_t$.

```math
h\Bigl(R_{j_0}^{\langle j_f \rangle},\; X_r^{\langle j_f \rangle},\; X_r^{\langle j_t \rangle}\Bigr) = R_{j_0}^{\langle j_t \rangle}.
```

**Proof.** We proceed by induction on $j_0$.

- **Base case ($j_0 = 0$).** Since $R_0^{\langle j_f \rangle} = g(X_r^{\langle j_f \rangle}, C_0)$, Axiom 1 gives $h(g(X_r^{\langle j_f \rangle}, C_0), X_r^{\langle j_f \rangle}, X_r^{\langle j_t \rangle}) = g(X_r^{\langle j_t \rangle}, C_0) = R_0^{\langle j_t \rangle}$.

- **Inductive step** ($j \to \text{next}(j)$). By associativity of $f$, $R_{\text{next}(j)}^{\langle j_f \rangle} = R_j^{\langle j_f \rangle} \mathbin{\odot_f} g(X_r^{\langle j_f \rangle}, C_{\text{next}(j)})$. Applying $h$ gives

  ```math
  \begin{aligned}
  h\Bigl(R_{\text{next}(j)}^{\langle j_f \rangle},\; X_r^{\langle j_f \rangle},\; X_r^{\langle j_t \rangle}\Bigr)
  &\overset{\text{Axiom 2}}{=} h\Bigl(R_j^{\langle j_f \rangle}, X_r^{\langle j_f \rangle}, X_r^{\langle j_t \rangle}\Bigr) \;\mathbin{\odot_f}\; h\Bigl(g\bigl(X_r^{\langle j_f \rangle}, C_{\text{next}(j)}\bigr), X_r^{\langle j_f \rangle}, X_r^{\langle j_t \rangle}\Bigr) \\
  &\overset{\text{IH + Axiom 1}}{=} R_j^{\langle j_t \rangle} \;\mathbin{\odot_f}\; g\bigl(X_r^{\langle j_t \rangle}, C_{\text{next}(j)}\bigr) \;=\; R_{\text{next}(j)}^{\langle j_t \rangle}. \qquad \blacksquare
  \end{aligned}
  ```

### The algorithm in code

We can now express online softmax in terms of the reduction operator, the per-element function, and the repair function.

```python
def f(a, b):
    return a + b

def g(r, c):
    return exp(c - r)

def h(t, r, r_next):
    return t * exp(r - r_next)

for i in range(M):
    r, t = -inf, 0.0
    for j in range(N):
        c = x[i, j]
        r_next = max(r, c)
        t = f(h(t, r, r_next), g(r_next, c))
        r = r_next
    for j in range(N):
        out[i, j] = g(r, x[i, j]) / t
```

## Examples

| Operator or case | Formula | Reduction operator $f$ | Term $g$ | Prefix $t$ | State $r \to r'$ | Substitution $C$ or auxiliary statistics $\mathbf{a}$ | Repair function $h$ and domain conditions |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Online softmax** | $y_j = \frac{e^{x_j-r}}{\sum_k e^{x_k-r}},\quad r = \max_k x_k$ | $a + b$ | $e^{c - r}$ | $\sum_{k \in A} e^{c_k - r}$ | Maximum $r \to r'$ | $c = x_j$ | $h = t e^{r - r'}$ |
| **RMSNorm $\to$ maximum** | $y = \max_j \frac{x_j}{\sqrt{r+\varepsilon}},\quad r = \operatorname{mean}_j(x_j^2)$ | $\max(a, b)$ | $c / \sqrt{r + \varepsilon}$ | $\max_{k \in A} g(r, c_k)$ | Mean square $r \to r'$ | $c = x_j,\quad \varepsilon > 0$ | $h = t \sqrt{r + \varepsilon} / \sqrt{r' + \varepsilon}$. The slope is positive for $r, r' \ge 0$. |
| **Weighted sum of attention value vectors** | $y = \sum_j e^{z_j-r}v_j,\quad r = \max_j z_j$ | $a + b$ | $v e^{z - r}$ | $\sum_{k \in A} v_k e^{z_k - r}$ | Maximum score $r \to r'$ | $C = v e^z,\quad g_0 = e^{-r} C$ | $h = t e^{r - r'}$. Evaluate each new term as $v e^{z - r'}$ inside the loop. |
| **Performer attention** | $y_i = \frac{\sum_j w_{ij}v_j}{\sum_j w_{ij}},\quad w_{ij} = \psi(q_i)^\top\psi(k_j)$, where $\psi$ is a random feature map. | $a + b$ | $\alpha e^{c_1 - r_1 - \beta c_2 c_3} / r_2$ | $\sum_{k \in A} g(\mathbf{r}, \mathbf{c}_k)$ | $(r_1, r_2) \to (r'_1, r'_2)$ | $C = \alpha e^{c_1 - \beta c_2 c_3}$ | $h = t (r_2 / r'_2) e^{r_1 - r'_1}$ for $r_2, r'_2 \ne 0$. |
| **Numerically stable $L^2$ norm** | $y = r\sqrt{\sum_j (x_j/r)^2},\quad r = \max_j \lvert x_j \rvert$. When $r=0$, $y=0$. | $a + b$ | $(c / r)^2$ | $\sum_{k \in A} (c_k / r)^2$ | Maximum absolute value $r \to r'$ | $c = \lvert x_j \rvert \ge 0$ | $h = t (r / r')^2$ for $r, r' > 0$. |
| **Sum of exponentials with squared ReLU** | $y = \sum_j e^{r-\operatorname{relu}(c_j)^2}$ | $a + b$ | $e^{r - \operatorname{relu}(c)^2}$ | $\sum_{k \in A} g(r, c_k)$ | Scalar $r \to r'$ | $C = \operatorname{relu}(c)^2$ | $h = t e^{r' - r}$ |
| **Sum with a shift** *(requires extra state)* | $y = \sum_j (c_j+r)$ | $a + b$ | $c + r$ | $\sum_{k \in A} (c_k + r)$ | Shift $r \to r'$ | The count is missing. Both $[0]$ and $[0,0]$ give $t=0$ when $r=0$. | No function $h(t, r, r')$ suffices. With $\mathbf{a} = n$, the repair is $t + n(r' - r)$. |
| **General sum of squared differences** *(requires extra state)* | $y = \sum_j (c_j-r)^2$ | $a + b$ | $(c - r)^2$ | $\sum_{k \in A} (c_k - r)^2$ | Arbitrary reference value $r \to r'$ | The sign is lost. The two inputs $c = \pm 1$ both give $t = 1$ when $r = 0$. | No function $h(t, r, r')$ suffices. With $(n, u)$, where $u = \sum_{k \in A}(c_k-r)$, the repair is $t + 2(r - r')u + n(r - r')^2$. For the old and new means, this reduces to $t + n(\mu - \mu')^2$. |

## Extending the method to variance

The paper gives variance as an example that Neptune cannot handle automatically. Let $\mu_N=\frac1N\sum_{i=1}^{N}x_i,t_N=\sum_{i=1}^{N}(x_i-\mu_N)^2$. Welford’s algorithm shows that we can update both the mean $\mu_N$ and the sum of squared deviations $t_N$ in a single pass. [Neptune, Section 4.2](https://arxiv.org/html/2510.08726v2#S4.SS2) · [Welford, 1962](https://doi.org/10.1080/00401706.1962.10490022)

Neptune’s method does not use the iteration count $j$.

```math
\begin{aligned}
\mu_{j+1}&=\mu_j+\frac{x-\mu_j}{j+1},\\
t_{j+1}&=\underbrace{t_j+j(\mu_j-\mu_{j+1})^2}_{\text{previous sum adjusted to the new mean}}
+\underbrace{(x-\mu_{j+1})^2}_{\text{contribution of the new sample}}.
\end{aligned}
```
