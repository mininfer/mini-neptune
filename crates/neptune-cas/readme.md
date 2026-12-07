# NeptuneCAS

When synthesizing a divide-and-conquer algorithm, [AutoLifter](https://arxiv.org/abs/2202.12193) automatically derives how to combine the results of individual subproblems. [RedFuser](https://arxiv.org/abs/2603.10026) fuses interdependent reductions into a single loop and updates their results incrementally.

Following a similar approach, we use a **Fold** to represent a reduction program. NeptuneCAS aims to fuse multiple Folds into a single Fold that can run in parallel and prove that it is equivalent to the original program.

## 1. How does a Fold represent a reduction program?

A Fold represents a single reduction. Its three parts initialize the state (`singleton`), merge states (`merge`), and produce the result (`finish`). Each part is an array. For a simple reduction such as sum(x), each array has length 1. A single Fold can also compute multiple variables at once.

Given several Folds that depend on one another and a set of final output expressions, how can we fuse them into a single equivalent Fold that can run in parallel? The `outputs` field specifies which results the program returns and in what order. The `domains` field records input conditions supplied by the caller, such as an external scalar always being positive (we may later extend this to support conditions similar to those in [`contract`]()).

The following definitions come from [`Define/Fold.lean`](lean/Define/Fold.lean).

```lean
structure FoldPlan where
  singleton : Array RawExpr
  merge : Array RawExpr
  finish : Array RawExpr

structure FoldProblem where
  folds : Array FoldPlan
  outputs : Array RawExpr
  domains : Domains := []
```

Consider the following program.

```
S = sum(x)
T = sum((x - S / N)**2)

return S / N, T / N
```

We can express the corresponding `FoldProblem` as follows.

```
let x := .elem 0

folds := #[
  sum(x),
  sumSquaredDeviation(x - producer 0 0 / N)
]

outputs := #[
  producer 0 0 / N,
  producer 1 0 / N
]
```

Here, producer 0 0 denotes the first output of the first Fold, S.

## 2. Calling the solver

Once we have defined a `FoldProblem`, we can call the NeptuneCAS solver.

```lean
def solve (p : FoldProblem) : Except RejectReason (Solution p)
```

On failure, the solver returns `RejectReason`. On success, it returns `Solution p`, which contains the fused `FoldPlan` and a proof of its correctness. This is similar to Rust’s `Result`.

```
structure Solution (p : FoldProblem) where
  plan        : FoldPlan
  closed      : Closed plan
  equivalent  : Equivalent p plan
  associative : Associative plan
  commutative : Commutative plan
```

A Solution consists of the fused FoldPlan and four mathematical proofs.
- closed (closure) shows that the generated Fold can run independently of the other Folds in the original program.
- equivalent (equivalence) shows that the generated Fold and the original program produce the same outputs under exact arithmetic.
- associative (associativity) shows that changing the grouping of reduction blocks during a merge leaves the result unchanged.
- commutative (commutativity) shows that swapping two reduction blocks leaves the result unchanged.

**Because the return type encodes the correctness requirements directly, every solver algorithm must provide a proof of correctness along with the FoldPlan it generates. The Lean kernel checks the proof.**

For a Lean example that illustrates this point, see https://lean-lang.org/doc/reference/latest/Basic-Types/Subtypes/

The `Equivalent` check is defined as follows.

```lean
namespace Graph

def evalPlan (f : FoldPlan) (ρ : Role → R) (xs : Tree R) : List R :=
  evalVector (inputs ρ (reduce f ρ xs) [] xs.size 0) f.finish


def evalProblem (p : FoldProblem) (ρ : Role → R) (xs : Tree R) : List R :=
  let out := p.folds.toList.foldl (fun prev f =>
    prev ++ [evalPlan f (outputsEnv ρ prev) xs]) []
  evalVector (outputsEnv ρ out) p.outputs

end Graph

def Equivalent (p : FoldProblem) (f : FoldPlan) : Prop :=
  ∀ {R : Type} [ExactReal R] (ρ : Role → R) (xs : Graph.Tree R),
    xs.valid p.domains ρ → Graph.evalPlan f ρ xs = Graph.evalProblem p ρ xs
```


For any input data satisfying the input conditions and any nonempty reduction tree, all outputs of the fused Fold must exactly match those of the original program.

$$
\boxed{
\begin{aligned}
\operatorname{Equivalent}(p,f)
\iff {}&
\forall R\in\operatorname{ExactReal},\ \forall\rho,\ \forall xs,\\
&\operatorname{Valid}(xs,p.\mathrm{domains},\rho)\\
&\Rightarrow
\operatorname{evalPlan}(f,\rho,xs)
=
\operatorname{evalProblem}(p,\rho,xs)
\end{aligned}
}
$$

We model program inputs as real numbers and set aside floating-point semantics for now. We first establish mathematical correctness and may later add formal constraints on floating-point arithmetic. Since the program may perform reductions in any order, the fused Fold must also satisfy associativity and commutativity.

## 3. Preventing the solver from bypassing proofs

`audit.lean` runs the checks during the Lean build.

## 4. A workflow where humans maintain the definitions and AI extends the Solver

Developers maintain the evaluation semantics, mathematical assumptions, and correctness requirements in [`Define/Fold.lean`](lean/Define/Fold.lean). AI can implement new solving strategies and write proofs in [`Solver`](lean/Solver). Callers continue to use the same `FoldProblem` interface even when the state representation or proof method changes.


## 6. quick start

Run the following commands from the `mini-neptune` root directory. The first builds and audits the Lean code. The second checks the numerical correctness of the solver’s results. The third checks numerical accuracy and counts reductions and kernel dispatches on the device.

```sh
(cd crates/neptune-cas/lean && lake --wfail build)
cargo test --locked -p neptune-cas --test solve
cargo test --locked -p mini-neptune --test matrix variance_large_offset_odd_extent
```
