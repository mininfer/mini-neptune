# Burn integration and performance tests

## Define a test with `#[mini_neptune_tests]`

Apply `#[mini_neptune_tests]` to a synchronous, non-generic Burn function to test the same computation for numerical agreement and fusion behavior. In this example from `softmax.rs`, the macro supplies two deterministic FP32 tensors at each of the three default shapes: `128×256`, `257×4097`, and `4096×4096`. [Test macro](../tests/macros/src/lib.rs) · [Softmax case](../tests/softmax.rs#L118) · [Default shapes](../tests/utils.rs#L60)

```rust
#[mini_neptune_tests]
fn centered_mass_with_bias(x: Tensor<2>, bias: Tensor<2>) -> Tensor<2> {
    let max = x.clone().max_dim(1);
    let mass = (x - max).exp().sum_dim(1);
    bias.clone() * bias + mass
}
```

| Attribute | Usage |
|---|---|
| `cases` | Supplies named input variants. For example, `cases = row_cases` yields `(label, shape, axis, expanded)` and passes the last three values to `rows(dev, shape, axis, expanded)`. The harness supplies an optional leading `&Device`. A function that takes only the device and omits `cases` builds its own inputs and runs once. |
| `tol` | Sets the numerical tolerance to `Tol::new(atol, rtol)` or `Tol::EXACT`. The default is `Tol::new(2e-7, 3e-5)`. |
| `route` | Defaults to `Target`, which generates both `function_name::parity` and `function_name::routing`. Use `route = Observe` to generate only the parity test. |

## Burn integration matrix

The Cargo test target is `matrix`, with its entry point in `tests/mod.rs`. Each `parity` test runs the same inputs in two separate processes, one with ordinary Burn and one with mini-neptune installed. The parent process compares the name, shape, dtype, and element values of every visible output. For finite values, a mini-neptune result $a$ and a Burn reference $b$ must satisfy $|a-b|\leqslant\mathrm{atol}+\mathrm{rtol}\,|b|$. NaNs must occur at the same positions, and infinities must match in sign. A case can also use `expect_values` to check a hand-computed or FP64 reference, or `expect_slice` to check a specific slice. [Matrix entry point](../tests/mod.rs) · [Execution and comparison](../tests/utils.rs)

Each `routing` test synchronizes the device around each variant and checks the change in the region counters. `One` requires exactly one region to run through mini-neptune, `Target` requires at least one, and `NoRegion` requires zero. All three require zero replays. `Replay` requires zero regions to run through mini-neptune and exactly one replay by Burn. The counters measure Burn regions. One region can dispatch several GPU kernels. [Routing assertions](../tests/utils.rs#L415)

Across five modules, 57 annotated functions generate 57 parity tests and 41 routing tests. Two additional tests inspect real Burn calls. `weighted_centering_indicators_dispatched_ir` checks the number of results produced by each reduction. `rounded_cutoff_reaches_the_repair_solver` checks that the threshold comparison and its select branches reach the repair solver intact. Together with the ignored-by-default Softmax timing test, the matrix contains 101 tests. [Weighted-centering case](../tests/normalization.rs#L159) · [Threshold case](../tests/sampling.rs#L144)

Run these commands from the mini-neptune repository root. WGPU is the default device. On Apple systems, the `metal` feature enables the native Metal device. Set `MINI_NEPTUNE_TEST_VARIANT` to select an input variant.

```sh
cargo test --locked --test matrix -- --list
MINI_NEPTUNE_TEST_DEVICE=wgpu cargo test --locked --test matrix parity -- --test-threads=1
MINI_NEPTUNE_TEST_DEVICE=metal cargo test --locked --test matrix routing -- --test-threads=1
MINI_NEPTUNE_TEST_VARIANT=primitives/3x7/axis1 cargo test --locked --test matrix softmax::rows -- --nocapture
```

## Performance test

`softmax::timing` runs `activation::softmax(x, 1)` on identical FP32 inputs in two successive processes, first with ordinary Burn and then with mini-neptune. Each process records the synchronized latency of the first call and compares its output element by element with an FP64 reference. It then runs 10 warm-up calls, times 50 synchronized calls, and reports their median. The test requires mini-neptune to handle all 61 calls in its process and zero calls in the Burn process, with zero replays in either. It reports latency without imposing a speed threshold. [Timing implementation](../tests/softmax.rs#L226)

```sh
SOFTMAX_SHAPE=128x256 MINI_NEPTUNE_TEST_DEVICE=metal \
  cargo test --release --locked --test matrix softmax::timing -- --ignored --nocapture
```

## Test case formulas

### [attention](../tests/attention.rs)

| Test case | Formula |
|---|---|
| `primitive_attention_scale` | $Y=\operatorname{softmax}_{k}(\alpha QK^\top)V,\quad \alpha\in\{1,\tfrac12\},\quad d=4$ |
| `primitive_attention_head_mapping` | $g\in\{1,2\},\quad j=\lfloor h/g\rfloor,\quad Y_h=\operatorname{softmax}_{k}(\tfrac12 Q_h K_j^\top)V_j$ |
| `finite_attention_mask_fill` | $Y=\operatorname{softmax}_{k}(\operatorname{where}(M,f,QK^\top))V,\quad f\in\{0,-10^4\}$ |
| `native_attention_options` | $A=QK^\top/\sqrt4,\quad Y_0=\operatorname{softmax}_{k}(A)V,\quad Y_1=\operatorname{softmax}_{k}(\operatorname{where}(k>i,-\infty,\tanh A_{ik}))V$ |
| `attention_qk_rounding_tie` | $(T,b)\in\{(\mathrm{FP32},2^{24}),(\mathrm{BF16},2^8)\},\quad s=T((b+1,b))=(b,b),\quad y=\operatorname{softmax}(s)\cdot(1,0)=\tfrac12$ |
| `native_attention_masked_tail` | $Q=K=0,\quad n_k=513,\quad Y=\operatorname{Attention}(Q,K,V;M),\quad \{k:\neg M_{ik}\}_{i=0}^2=(\varnothing,\{512\},\{0,512\}),\quad Y_1=V_{512},\quad Y_2=(V_0+V_{512})/2$ |
| `narrow_before_widen` | $x=(256,257),\quad b=\operatorname{BF16}(x),\quad Y_b=\operatorname{BF16}(\operatorname{softmax}(b)),\quad Y_f=\operatorname{softmax}(\operatorname{FP32}(b)),\quad Y_b=Y_f=(\tfrac12,\tfrac12)$ |
| `mask_fill_halfway` | $x=\operatorname{BF16}(256,17),\quad M=(0,1),\quad Y=\operatorname{softmax}(\operatorname{FP32}(\operatorname{where}(M,\operatorname{BF16}(257),x)))=(\tfrac12,\tfrac12)$ |
| `step_two_after_softmax` | $P=\operatorname{softmax}_1(X),\quad Y=P_{:,[1,3,0,2,4]}$ |
| `row_sum_reshaped_to_column_bias` | $X=A_{:,1:4},\quad s_j=\sum_k X_{jk},\quad Y_{ij}=X_{ij}+s_j$ |
| `q_slice_and_untouched_tail` | $X=A_{:,1:6},\quad Z=X/\sqrt{\operatorname{mean}_1(X^2)+10^{-5}},\quad a=Z_{:,2:4},\ b=Z_{:,0:2},\quad Y=\operatorname{concat}(a\cos\theta-b\sin\theta,\ b\cos\theta+a\sin\theta,\ Z_{:,4:5})$ |

### [normalization](../tests/normalization.rs)

$$
\mu=\operatorname{mean}_j(x_j),\qquad c_j=x_j-\mu,\qquad v=\operatorname{mean}_j(c_j^2),\qquad \epsilon=10^{-5},\qquad g=\lfloor c/2\rfloor,\quad G_c=\{2\lfloor c/2\rfloor,\,2\lfloor c/2\rfloor+1\}.
$$

| Test case | Formula |
|---|---|
| `affine_layernorm_odd_shift_and_constant` | $y_j=\gamma_j c_j/\sqrt{v+\epsilon}+\beta_j,\quad n=5$ |
| `rmsnorm_sliced_odd_hidden` | $X=A_{1:3,0:5},\quad Y_{ij}=\gamma_j X_{ij}/\sqrt{\operatorname{mean}_k X_{ik}^{2}+\epsilon}$ |
| `odd_spatial_constant_group` | $\mu_g=\operatorname{mean}_{h\in G_c,u} X_{hu},\quad v_g=\operatorname{mean}_{h\in G_c,u}(X_{hu}-\mu_g)^2,\quad Y_{cw}=\operatorname{SiLU}(\gamma_c(X_{cw}-\mu_g)/\sqrt{v_g+\epsilon}+\beta_c)$ |
| `causal_video_per_time_group` | $\mu_{tg}=\operatorname{mean}_{h\in G_c,u} X_{htu},\quad v_{tg}=\operatorname{mean}_{h\in G_c,u}(X_{htu}-\mu_{tg})^2,\quad Y_{ctw}=\operatorname{SiLU}((X_{ctw}-\mu_{tg})/\sqrt{v_{tg}+\epsilon})$ |
| `zero_prefix_zero_row_and_square_overflow` | $a=\max_j\lvert x_j\rvert+10^{-12},\quad s=\sum_j(x_j/a)^2,\quad y_i=x_i/(a\sqrt{s}+10^{-12})$ |
| `weighted_centering_u` | $q_j=dy_j\gamma_j,\quad U=\sum_j q_j c_j=3$ |
| `weighted_centering_indicators` | $x_{ij}=\mathbf1[a_{ij}<0],\quad q_{ij}=\mathbf1[b_{ij}<0],\quad U_i=\sum_j q_{ij}(x_{ij}-\operatorname{mean}_k x_{ik})=64(-1)^i$ |
| `weighted_centering_indicators_dispatched_ir` | $U=\sum_j q_j(x_j-\mu),\qquad \operatorname{arity}_{\mathrm{reduce}}(\mathrm{IR}_{\mathrm{in}})=(1,1),\quad\operatorname{arity}_{\mathrm{reduce}}(\mathrm{IR}_{\mathrm{out}})=(3)$ |
| `full_dx_nonuniform_gamma` | $q_j=dy_j\gamma_j,\quad r=(v+\epsilon)^{-1/2},\quad dx_j=r(q_j-\bar q-c_jr^2\,\operatorname{mean}_k(q_kc_k))$ |
| `covariance` | $C=\operatorname{mean}_j[(x_j-\bar x)(y_j-\bar y)];\quad W=\sum_jw_j,\quad \mu_x^w=\sum_j w_jx_j/W,\quad \mu_y^w=\sum_j w_jy_j/W,\quad C_w=\sum_jw_j(x_j-\mu_x^w)(y_j-\mu_y^w)/W$ |
| `third_moment_and_skewness` | $M_3=\sum_j c_j^3,\quad Y_{\mathrm{m3}}=M_3,\quad Y_{\mathrm{skew}}=(M_3/5)/(v+\epsilon)^{3/2}$ |
| `layernorm_linear` | $a_j=\gamma_j c_j/\sqrt{v+\epsilon}+\beta_j,\quad Y_h=\sum_j a_j W_{hj}+b_h,\quad H\in\{1,2\}$ |
| `large_auxiliary_weight_times_zero` | $x_j=1,\ q_j=2^{126},\quad U=\sum_{j=0}^{31}q_j(x_j-\mu)=0$ |
| `welford_anchor_square_overflow` | $x_0=-2^{62},\quad x_{1:1024}=2^{62},\quad y_j=c_j/\sqrt{v+\epsilon}$ |
| `chan_empty_lane_large_mean` | $b=2^{66},\ d=2^{60},\ x=(b-d,b+d)^{\times 8},\quad Y=(\sum_j c_j^2)/d^2=16$ |
| `second_moment_distinct_sources` | $x=(0,0,0),\ y=(1,3,5),\quad M_2=\sum_j(y_j-\bar x)^2=35$ |

### [precision](../tests/precision.rs)

$$
B(x)=\operatorname{BF16}(x),\qquad F(x)=\operatorname{FP32}(x),\qquad
N(x,\gamma)=B\!\left(\frac{F(x)}{\sqrt{\operatorname{mean}_1(F(x)^2)+10^{-5}}}\odot\gamma\right),\qquad
A(n,s,b)=F\!\left(B\!\left(B(n\odot B(1+s))+b\right)\right).
$$

| Test case | Formula |
|---|---|
| `sliced_tiny_positive_exponent` | $X=(9,0,1),\ x=X_{1:3},\quad y=x/\operatorname{mean}(x^{10^{-10}})=(0,2)$ |
| `fractional_moment_preserves_sibling_view` | $x=X_{0,:},\ t=X_{1,:},\ c=x-\bar x,\quad (y,t)=(c/\operatorname{mean}(\lvert c\rvert^{3/2})+t,\ t)$ |
| `sliced_mixed_magnitudes` | $X=A_{:,1:24},\quad Y_{ij}=X_{ij}/\operatorname{mean}_{k} X_{ik}$ |
| `twenty_three_max_values_follow_burn` | $x=(\mathrm{F32}_{\max})^{\times 23},\quad u=\operatorname{mean}_{\mathrm{Burn}}(x),\quad (y,u)=(x/u,u)$ |
| `sliced_hidden_and_offset_modulation` | $x=X_{2:6,:},\ n=N(x,\gamma),\quad y=A(n,T_{1,1,:},T_{1,0,:})$ |
| `three_segment_mask_where_adaln` | $k(i)=\mathbf1[i\ge2]+\mathbf1[i\ge5],\quad n=N(X,\gamma),\quad y_i=A(n_i,T_{k(i),1,:},T_{k(i),0,:}),\quad 0\le i<7$ |

### [sampling](../tests/sampling.rs)

$$
m=\max_j z_j,\quad d_j=z_j-m,\quad w_j=e^{d_j},\quad Z=\sum_j w_j,\quad
W_j^{\ge}(\delta)=\operatorname{where}(z_j<m+\delta,0,w_j),\quad
W_j^{>}(\delta)=\operatorname{where}(z_j\le m+\delta,0,w_j),\quad
D(\delta)=\sum_j W_j^{\ge}(\delta).
$$

| Test case | Formula |
|---|---|
| `logsumexp_shift_in_both_directions` | $L=m+\ln Z,\quad z\in\{(0,0,0),(1000,999,998),(-1000,-1001,-1002)\}$ |
| `centered_entropy_uniform_shifted_partial_and_empty` | $H=\operatorname{where}(Z>0,\ln Z-(\sum_j w_jd_j)/Z,0)$ |
| `partition_peaks_plateau_and_mask` | $\delta=\ln(0.1),\quad Y=D(\delta)$ |
| `normalized_peaks_plateau_and_mask` | $\delta=\ln(0.1),\quad p_j=\operatorname{where}(D(\delta)>0,W_j^{\ge}(\delta)/D(\delta),0)$ |
| `guarded_all_masked_probabilities` | $z_j=-\infty,\quad \delta=\ln(0.1),\quad p_j=\operatorname{where}(D(\delta)>0,W_j^{\ge}(\delta)/D(\delta),0)=0$ |
| `rounded_cutoff_partition` | $\delta=-0.75,\quad t=\operatorname{FP32}(m+\delta),\quad P_{\lt}=\sum_j\operatorname{where}(z_j<t,0,w_j),\quad P_{\le}=\sum_j\operatorname{where}(z_j\le t,0,w_j)$ |
| `rounded_cutoff_reaches_the_repair_solver` | $C\in\{\mathrm{Lt},\mathrm{Le}\},\quad g(z,m)=\operatorname{select}(C(z,\operatorname{Add}(m,-0.75)),0,\exp(z-m)),\quad (\mathrm{Max},g,\mathrm{Sum})\mapsto\mathrm{UnsupportedExpression}$ |
| `strict_vs_inclusive_ties` | $\sum_j W_j^{\ge}(-1)-\sum_j W_j^{>}(-1)=127e^{-1}$ |
| `ninth_candidate_in_tail` | $(D_0(-1),D_1(-1))=(1+7e^{-1},1+8e^{-1})$ |
| `nonempty_underflowed_denominator` | $m=\max_j x_j,\quad D=\sum_j e^{y_j},\quad Y=\sum_j(e^{x_j-m}y_j/D)=-16256$ |
| `independent_max_local_overflow` | $Y=\sum_j\exp(y_j-2.5\max_k x_k)=128$ |
| `zero_factor_keeps_prefix` | $x=(0^{\times128},1^{\times128}),\quad Y=\sum_{j=0}^{255}1\cdot\max_k x_k=256$ |
| `positive_factor_keeps_zero_maximum` | $Y_i=\sum_j y_{ij}((\max_k x_{ik})^2+1),\quad Y=(4,25)$ |
| `cancelled_signed_sum` | $D=\sum_j w_j s_j,\quad s=(1,-1)^{\times64},\quad y_j=\operatorname{where}(\lvert s_j/D\rvert>1,7,s_j)=7$ |
| `performer_independent_denominator` | $m=\max_j x_j,\quad D=\sum_j(\lvert y_j\rvert+0.05),\quad Y=\sum_j(e^{x_j-m}y_j/D)$ |

### [softmax](../tests/softmax.rs)

$$
m_a=\max_a X,\qquad E_a(X)=\exp(X-m_a),\qquad Z_a(X)=\sum_a E_a(X),\qquad S_a(X)=E_a(X)/Z_a(X).
$$

| Test case | Formula |
|---|---|
| `rows` | $P=S_a(X),\quad a\in\{0,1\}$ |
| `special_values` | $P=S_1(X),\quad X=[(-\infty,-\infty,-\infty,-\infty),(-\infty,2,3,-\infty),(+\infty,1,+\infty,-\infty),(1,2,\mathrm{NaN},0)]$ |
| `shared_probability_squared_plus_input` | $P=S_1(X),\quad Y=P\odot P+X$ |
| `centered_mass_with_bias` | $Y=b\odot b+Z_1(X)$ |
| `two_inputs_bias_squared_plus_mass` | $X_{0,:}=-\infty,\quad Y=b\odot b+Z_1(X)$ |
| `centered_mass_with_slowly_increasing_maximum` | $n=32768,\quad x_j=j\,2^{-26},\quad Z=\sum_{j=0}^{n-1}\exp(x_j-x_{n-1})$ |
| `overflow_when_maximum_is_added` | $x=(100,101),\quad u=\exp(x+\max x),\quad p=u/\sum_j u_j=(\mathrm{NaN},\mathrm{NaN})$ |
| `escaped_exponentials` | $(P,E)=(S_1(X),E_1(X))$ |
| `expected_value` | $Y_i=\sum_j S_1(X)_{ij}W_{ij},\quad Y=(39/7,8/7)$ |
| `broadcast_mask_gain_bias` | $L=\operatorname{where}(M,-\infty,X/2),\quad Y=S_1(L)\odot\gamma+\beta$ |
| `transposed_input_and_live_sibling` | $V=X^\top,\quad (P,V)=(S_1(V),V)$ |
| `timing` | $P=S_1(X),\quad t_{\mathrm{warm}}=(t_{(25)}+t_{(26)})/2,\quad t_{(1)}\le\dots\le t_{(50)}$ |
