# Theory and proofs

The Neptune paper studies how to fuse a producer reduction whose result is used inside a consumer reduction. [Neptune, sections 3 and 4](https://arxiv.org/html/2510.08726v2#S3)

## Stable Softmax and Break-and-Repair

Numerically stable Softmax uses two reduction passes over each row and a third pass to write the probabilities. The examples below assume nonempty rows of finite values.

```python
for i in range(M):
	m = -inf
	for j in range(N):  # Producer reduction: find the row maximum.
		m = max(m, x[i, j])

	s = 0.0
	for j in range(N):  # Consumer reduction: sum exponentials using the final maximum.
		s += exp(x[i, j] - m)

	for j in range(N):  # Normalize and write each output.
		out[i, j] = exp(x[i, j] - m) / s
```

Even the first term of the second pass, `exp(x[i, 0] - m)`, depends on the final maximum `m`. The first pass determines that maximum after scanning all `N` elements.

![Neptune Figure 1. The original denominator calculation, naive fusion with incorrect dependencies, and correct fusion with a repair term.](assets/neptune_fig1.png)

Figure 1 shows the denominator calculation in isolation. Panels (a) and (d) show the original max, exponential, and sum. Panels (b) and (e) show the error from using a running maximum without correcting earlier terms. Panels (c) and (f) show the repaired result. [Neptune, Figure 1](https://arxiv.org/html/2510.08726v2#S2.F1)

*Neptune* (PLDI 2026) calls its two-step approach **Break-and-Repair**. The two reductions share one scan and keep a constant amount of reduction state per row. The shared scan saves a read of the row from GPU memory when computing the denominator. [Neptune, sections 4.1 and 4.2](https://arxiv.org/html/2510.08726v2#S4.SS1)

1. **Break.** Fuse the producer and consumer into the same scan. The consumer accumulates a partial sum $t$ relative to the current producer state $r$, the running maximum.
2. **Repair.** When a new sample or a block merge changes $r$ to $r'$, apply $h(t,r,r')$ to express the old sum relative to the new maximum. The update uses the saved sum and the two maxima, so it can reuse earlier contributions without reading their samples again.

For Softmax, the repair multiplies the old sum by $\exp(r-r')$. The final pass still normalizes each sample and writes its probability.

```python
def f(a, b):  # Combine two consumer values.
	return a + b

def g(r, c):  # Compute the contribution of sample c at state r.
	return exp(c - r)

def h(t, r, r_next):  # Express the old partial sum at the new maximum.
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

## Repairing a partial reduction

The Tag Update Lemma explains when $h$ can repair a whole reduction from its partial result. Let $r$ and $r'$ be the old and new producer states, $c$ a sample, and $x \mathbin{\odot_f} y = f(x,y)$ the consumer's associative combine operation. The repair must satisfy two laws over the stated domain. [Neptune, equations (3) and (4) and Lemma 4.3](https://arxiv.org/html/2510.08726v2#S4.SS1)

**Argument replacement.** Repairing a single contribution gives the contribution computed at the new producer state.

$$
h\bigl(g(r,c), r, r'\bigr) = g(r',c).
$$

**Preservation of the combine operation.** You can combine the partial results before or after repairing them.

$$
h\bigl(x \mathbin{\odot_f} y, r, r'\bigr)
  = h(x,r,r') \mathbin{\odot_f} h(y,r,r').
$$

Let $T_B(r)$ be the result of combining the contributions $g(r,c)$ for the samples in block $B$. The two laws give $h(T_B(r),r,r')=T_B(r')$ by induction over the samples. When the reduction uses the consumer's identity as a partial result, the repair must also preserve that identity.

The same repair gives the original result in exact arithmetic whether the schedule updates a single running state or merges independent blocks in a parallel tree. For two blocks with states $(r_A,t_A)$ and $(r_B,t_B)$, first combine the producer states using $r^* = r_A \oplus r_B$. Then repair both consumer states to that common producer state and combine them.

$$
t^* = h(t_A,r_A,r^*) \mathbin{\odot_f} h(t_B,r_B,r^*).
$$

For stable Softmax, block $B$ keeps $m_B=\max_{i\in B} x_i$ and $s_B=\sum_{i\in B}\exp(x_i-m_B)$. Merging two nonempty blocks with finite maxima gives

$$
m=\max(m_A,m_B), \qquad s=e^{m_A-m}s_A+e^{m_B-m}s_B.
$$

The merge works across SIMD lanes, threadgroups, or Split-K partitions. Each multiplier applies to the whole partial sum for its block. [Neptune's rolling and Split-K updates](https://arxiv.org/html/2510.08726v2#S4.SS2)

## Auxiliary statistics

### Mean and variance

Sample variance uses two reduction passes over a row. The first computes its mean. The second sums the squared deviations from that mean. The examples below assume finite values and at least two samples per row.

```python
for i in range(M):
	total = 0
	for j in range(N):  # Producer reduction: compute the row mean.
		total += x[i, j]
	m = total / N

	t = 0
	for j in range(N):  # Consumer reduction: use the final mean.
		t += (x[i, j] - m) ** 2

	out[i] = t / (N - 1)
```

If the two passes share one loop, the running mean can change after earlier squared deviations have entered the sum. Neptune's algebraic solver fails to derive a repair for this case. A Welford-style algorithm can compute both reductions in one pass. [Neptune, section 4.2](https://arxiv.org/html/2510.08726v2#S4.SS2)

For a block $B$, let $S_B(c)=\sum_{i\in B}(x_i-c)^2$ be the sum of squared deviations at center $c$. The blocks `[0, 0]` and `[0, 0, 0]` both have mean $m=0$ and $S_B(m)=0$. At the new center $m'=1$, their sums are 2 and 3. A repair that receives only $(S_B(m),m,m')$ gets $(0,0,1)$ for both blocks. It needs the sample count to tell the blocks apart.

NeptuneCAS expands each squared deviation at the new center in terms of its deviation at the old center. With $\delta=m-m'$ and $n=|B|$, the block sum is

$$
S_B(m') = S_B(m) + 2\delta \sum_{i\in B}(x_i-m) + n\delta^2.
$$

The middle term vanishes because $m$ is the mean of the samples in $B$. The last term contributes one copy of $\delta^2$ per sample. Given the block mean and the exact sample count, NeptuneCAS derives and verifies the repair in exact arithmetic. [Lean derivation and proof](../crates/neptune-cas/lean/Tests/AuxBasis.lean#L42)

$$
S_B(m') = S_B(m) + n(m-m')^2.
$$

The rolling update starts with the first sample as the mean of a one-sample block. At each step, `h` repairs the old sum using the old count `n`. The update then adds `g(m_next, c)`, the incoming sample's contribution at the new mean.

```python
def f(a, b):  # Combine two consumer values.
	return a + b

def g(m, c):  # Compute the squared deviation of sample c.
	return (c - m) ** 2

def h(t, m, m_next, n):  # Recenter the sum for the n earlier samples.
	return t + n * (m - m_next) ** 2

for i in range(M):
	m, n, t = x[i, 0], 1, 0
	for j in range(1, N):
		c = x[i, j]
		n_next = n + 1
		m_next = m + (c - m) / n_next
		t = f(h(t, m, m_next, n), g(m_next, c))
		m, n = m_next, n_next

	out[i] = t / (n - 1)
```

### Weighted centering in Burn

The same approach applies to the weighted centered sum that Mini-Neptune rewrites in Burn. For fixed sample weights $q_i$, the auxiliary statistic is the sum of the weights.

$$C_B(m)=\sum_{i\in B}q_i(x_i-m),\qquad Q_B=\sum_{i\in B}q_i.$$

Moving the center from $m$ to $m'$ changes each weighted term by $q_i(m-m')$. Adding those changes gives the repair

$$C_B(m')=C_B(m)+(m-m')Q_B.$$

The weight sum must cover the same samples as the centered sum. When the graph lacks that sum, NeptuneCAS requests it as an auxiliary reduction. Mini-Neptune checks the indexing and the FP32 evaluation before applying the rewrite. For eligible inputs, it computes $\sum x_i$, $\sum q_i$, and $\sum q_i x_i$ in one Linalg reduction. It obtains the mean from $\sum x_i$ and applies the repair to the weighted sum computed at center zero. [Burn rewrite](../src/linalg/neptune_opt.rs#L766) · [Implementation](implementation.md#neptunecas)

### Centered covariance

The same expansion explains why a centered covariance can be expressed in terms of raw sums. For weights $w_i$ and centers $a,b$,

$$
\sum_i w_i(x_i-a)(y_i-b)
 = \sum_i w_i x_i y_i
 - b \sum_i w_i x_i
 - a \sum_i w_i y_i
 + ab \sum_i w_i.
$$

This identity describes which statistics suffice in exact arithmetic. A compiler implementation still needs a supported source pattern, compatible statistics, and a safe evaluation order. [Auxiliary-statistic definitions](../crates/neptune-cas/lean/Define/AuxBasis.lean) · [Block proof](../crates/neptune-cas/lean/Verification/AuxBasisSound.lean)

## Proof assumptions and floating-point execution

The checker proves refinement for accepted plans over the stated real-valued model. Its assumptions include the declared variable domains and any facts about the samples behind an auxiliary statistic. The proof does not establish that the importer supplied those facts correctly or that a GPU evaluates the same identity bit for bit. [Plan soundness](../crates/neptune-cas/lean/Verification/Soundness.lean)

For example, an exponential is strictly positive over the reals, but it can underflow to zero in FP32. An all-negative-infinity Softmax row also needs the behavior of the source operation instead of the finite-block formula above. The optimizer checks its floating-point preconditions, and device tests compare the resulting behavior at the Burn boundary. [Floating-point checks](../crates/neptune-cas/lean/Verification/FloatSafety.lean) · [Correctness and evaluation](evaluation.md)
