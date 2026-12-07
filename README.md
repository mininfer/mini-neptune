# Mini-Neptune

We are trying to reproduce [Neptune](https://arxiv.org/abs/2510.08726v2) on [Burn](https://github.com/tracel-ai/burn)’s GPU fusion backend.

## Documentation

- [Theory: break and repair](docs/theory.md)
- [NeptuneCAS](crates/neptune-cas/readme.md)
- [Architecture, Compiler Pipeline & NeptuneCAS](docs/implementation.md)
- [Correctness & Evaluation](docs/evaluation.md)
- [MiniMax H3 & Benchmarks](https://github.com/mininfer/minimax-h3)
- [Known issues and room for optimization — Mini-Neptune’s fused attention still trails native Metal on MiniMax H3 case 01](https://github.com/mininfer/minimax-h3/blob/main/docs/known-issue-case01-attention.md)

## Quick Start

### Use Mini-Neptune in a Burn application

Add Mini-Neptune as a path dependency in your application. Keep the CubeCL runtime that your application uses.

```toml
[dependencies]
mini-neptune = { path = "../mini-neptune", default-features = false }
```

Pin your Burn dependencies to the revision in [Cargo.toml](Cargo.toml) and copy the CubeCL `[patch]` entries into your workspace manifest. Install the pinned Lean toolchain before building. Register the plugin before Burn starts its first CubeCL fusion stream, then use the normal tensor API. [Native build requirements](docs/implementation.md#native-build)

```rust
mini_neptune::install()?;
let probabilities = burn::tensor::activation::softmax(input, 1);
```

## Tests

```sh
# From the mini-neptune checkout (WGPU by default)
cargo test --locked --workspace --lib                   # Library tests
cargo test --locked -p neptune-cas --test solve          # Fold outputs vs. the source formulas
cargo test --locked --test matrix softmax::rows::parity  # Row-wise Softmax vs. Burn

# Native Metal
MINI_NEPTUNE_TEST_DEVICE=metal cargo test --locked --features metal --workspace --lib
MINI_NEPTUNE_TEST_DEVICE=metal cargo test --locked --features metal --test matrix softmax::rows::parity
```

To check the Lean proofs, use the toolchain pinned in [lean-toolchain](crates/neptune-cas/lean/lean-toolchain) and run `lake --wfail build` from `crates/neptune-cas/lean`.
