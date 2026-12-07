# Correctness and evaluation

The tests check the repair formula, the Linalg rewrite, and the behavior seen by a Burn application. These checks cover different failures. A correct algebraic repair can still produce a wrong result if the importer selects the wrong axis or the lowerer changes a rounding boundary.

The [test suite description](tests.md) documents the test macro, Burn parity and routing checks, the timing procedure, and the formula for each case.

## Lean and the compiler

Compiler unit tests live under `src/`. [Rust Linalg tests](../src/linalg/tests) exercise operation construction, fusion and repair through the Linalg implementation. The [NeptuneCAS integration tests](../crates/neptune-cas/tests/solve.rs) call the public Rust API. They evaluate the returned fold on concrete inputs both sequentially and at every split into two nonempty blocks. The target values come from the original formulas. The repository-level `tests/` directory holds the Burn integration matrix and its helpers.

The [Lean audit](../crates/neptune-cas/lean/Audit.lean) checks the solution type, proof dependencies and v4 export. Both builds run the audit. From the repository root run the following commands to rebuild the proofs and compare numerical outputs.

```sh
(cd crates/neptune-cas/lean && lake --wfail build)
cargo test --locked -p neptune-cas --test solve
```

The compiler tests exercise admitted and rejected rewrites. Some cases run the same operation through ordinary Burn, directly lowered Linalg, and optimized Linalg. A difference between the first two points to import or lowering. A difference introduced by the third points to the rewrite or the lowering chosen for it. [Linalg rewrite tests](../src/linalg/tests/repairs.rs) · [Stage comparisons](../src/fuser.rs#L959)

## Burn output parity and routing

The integration matrix runs ordinary Burn and Burn with Mini-Neptune in separate processes. It checks the shape, dtype, and values of every visible output. Tests use case-specific tolerances for finite values. They compare NaNs by position and infinities by sign. Some cases also check a separately computed reference. [Matrix runner](../tests/utils.rs#L368) · [Numerical comparisons](../tests/utils.rs#L19)

```sh
cargo test --locked --test matrix parity
cargo test --locked --test matrix routing -- --nocapture
```

The routing tests answer a separate question. Each case can require that Mini-Neptune handles a region, that Burn keeps it, or that a selected region replays through Burn. Passing parity alone does not show which route ran. The default test device is WGPU. Choose another device through `MINI_NEPTUNE_TEST_DEVICE` as supported by the build, and check the reported backend and dtype support when reading results. [Route assertions](../tests/utils.rs#L415) · [Test device selection](../tests/utils.rs#L31)

`NEPTUNE_DUMP_IR=1` prints the imported and optimized Linalg. `NEPTUNE_TRACE_DISPATCH=1` prints Mini-Neptune's dispatch names. The `stats()` counters report completed and replayed Burn regions alongside selected dispatch counts. [Diagnostics](../src/lib.rs)

## Performance measurements

The standalone Softmax timing test compares the same Burn graph with the plugin enabled and disabled. Run it in release mode. Check numerical parity and inspect routing separately before interpreting timings. Model generation and component benchmarks live in the [MiniMax H3 repository linked from the README](../README.md#documentation). [Softmax timing test](../tests/softmax.rs)

```sh
cargo test --release --locked --test matrix softmax::timing -- --ignored --nocapture
```
