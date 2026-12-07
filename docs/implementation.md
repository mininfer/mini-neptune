# Architecture and compiler pipeline

Mini-Neptune registers a fusion provider for Burn's CubeCL backend. Applications keep calling Burn tensor operations. The provider selects a region, imports it into pliron-linalg, applies supported algebraic rewrites, and dispatches CubeCL kernels. [Registration API](../src/lib.rs) · [Fusion provider](../src/fuser.rs)

```mermaid
flowchart LR
    burn["Burn OperationIr stream"] -->|Select and import a region| ir["Linalg SSA"]
    ir -->|Rewrite eligible reductions| opt["Optimized Linalg SSA"]
    opt -->|Lower| plan["CubeCL execution plan"]
    plan -->|Execute| gpu["GPU dispatches"]
```

[Open the compiler architecture diagram](architecture.html)

## Region selection and specialization

Burn passes a stream of `OperationIr` operations to the fuser. Mini-Neptune tracks produced values, external inputs, and which output is still visible. It offers an eligible prefix to Burn's fusion competition. Its score accounts for intermediate reads and writes that it can avoid. A region with values that the compiler cannot safely bind or preserve stays with Burn.

The persisted fusion state contains the source operations. When Burn runs the selected region, the fuser binds the actual tensor handles, dimensions, and scalar values. It then compiles or reuses a plan for those parameters and the device. If the selected region declines execution, Burn replays the original operations. [Boundary tracking and execution](../src/fuser.rs)

## Linalg import and lowering

The importer maps Burn tensor IDs to Linalg SSA values. Index maps express which coordinates an operand reads. Reduction dimensions and scalar operation bodies express the computation independently of the GPU schedule. This lets the optimizer trace the value consumed by a reduction back to its producer and check whether the two reductions describe the same samples. [Burn importer](../src/operation_ir_to_linalg.rs) · [Linalg representation](../src/linalg/mod.rs)

For an admitted Softmax pattern, the compiler can replace the separate maximum and exponential-sum reductions with a multi-result reduction. Its state holds a maximum and a sum expressed relative to that maximum. The reduction body repairs the two partial sums when their maxima differ. A following elementwise operation writes the normalized probabilities. [Linalg rewrites](../src/linalg/neptune_opt.rs)

The lowerer verifies the function, composes eligible elementwise operations into their consumers, and plans dispatches and buffers. Device capabilities, indexing, and scalar bodies determine when a region uses a workgroup reduction, a generated loop, or a matrix library. A selected Burn region can generate several dispatches. For example, the current generic Attention path describes QK, normalization, and PV as separate Linalg operations. [Lowering entry](../src/lower/mod.rs) · [Attention import](../src/linalg/ops.rs) · [Contraction lowering](../src/lower/contraction.rs)

## NeptuneCAS

NeptuneCAS accepts a [FoldProblem](../crates/neptune-cas/src/define.rs) containing an ordered graph of reductions over the same rows and a list of requested outputs. Each fold has three expression vectors. They initialize one row, merge two nonempty blocks, and read out the result. The [Rust entry](../crates/neptune-cas/src/lib.rs) returns one closed fold or a rejection.

[Define](../crates/neptune-cas/lean/Define/Fold.lean) specifies execution and the type `Solution p`. A successful Lean result contains the plan and proofs of closure, equivalence to the input graph, associativity and commutativity. [Solver](../crates/neptune-cas/lean/Solver/Graph.lean) composes proofs as it extends the processed prefix. A rule can also construct a complete solution directly, as in [constant factoring](../crates/neptune-cas/lean/Solver/Scalar.lean).

The `Solution.reordered` theorem relates the original graph and the returned plan across different nonempty reduction trees when their leaves agree up to permutation, including multiplicities. This guarantee uses exact arithmetic. The optimizer separately checks the index maps, initialization, count representation and supported floating-point operations. The [v4 entry](../crates/neptune-cas/lean/NeptuneCAS.lean) sends only the executable plan to Rust.

For variance, the fused state holds the original sum, the block center and the sum of squared deviations. [Linalg lowering](../src/linalg/neptune_opt.rs) adds a shared count and skips empty partitions. [CubeCL lowering](../src/lower/loops.rs) can inline both initialization and a row-local readout into the reduction kernel.

### Native build

The native build targets Apple Silicon macOS and glibc Linux on arm64 or x86-64. The Linux build has been verified on arm64. Put a C compiler, `nm`, and Elan on `PATH`. Install the Lean toolchain specified in [lean-toolchain](../crates/neptune-cas/lean/lean-toolchain) before building.

```sh
elan toolchain install leanprover/lean4:v4.36.0
```

[Build-time audit](../crates/neptune-cas/lean/Audit.lean) enforces the axiom allowlist in both Lake and Cargo. Cargo builds a static archive from the FFI entry and its transitive imports. The C bridge initializes the Lean runtime and passes each request and reply across the Rust boundary. [Cargo build](../crates/neptune-cas/build.rs) · [C bridge](../crates/neptune-cas/src/bridge.c)
