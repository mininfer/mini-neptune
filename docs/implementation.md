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

NeptuneCAS is a Lean library embedded behind a Rust interface. Rust extracts a `RepairProblem` from a candidate Linalg reduction. The problem contains the scalar expression, reducer kind, variable roles, and the domain and producer facts the caller supplies. Rust encodes the request, calls the native bridge, and decodes the reply before it decides whether to rewrite the graph. [Request types](../crates/neptune-cas/src/define.rs#L179) · [Rust entry](../crates/neptune-cas/src/lib.rs)

| Layer | Responsibility |
| --- | --- |
| [Define](../crates/neptune-cas/lean/Define/All.lean) | Defines expressions, candidate types, domains, and the semantics of block statistics. |
| [Solver](../crates/neptune-cas/lean/Solver/All.lean) | Proposes a scalar recipe or drafts an auxiliary-statistic candidate. |
| [Verification](../crates/neptune-cas/lean/Verification/All.lean) | Checks candidate equivalence and preconditions, and proves refinement for accepted plans. |
| [Runtime](../crates/neptune-cas/lean/Runtime/Pipeline.lean) | Calls the solver and verifier in order, then encodes the accepted result or rejection for Rust. |

Solver and Verification each depend on Define. Pipeline calls the solver and passes its candidate value to the verifier. Keep this dependency direction when adding rules or checks. [Pipeline](../crates/neptune-cas/lean/Runtime/Pipeline.lean)

The pipeline first tries a scalar repair. For a sum consumer it can also try an auxiliary candidate. The verifier can accept a repair, request a missing statistic, or reject the problem. The Rust optimizer still checks the result against the specific Linalg operation and its floating-point constraints. The connected weighted-centering rule checks the source and the representable range of its statistics before writing a new reduction. [Candidate admission](../crates/neptune-cas/lean/Verification/Plan.lean) · [Weighted-centering device test](../tests/normalization.rs)

```mermaid
flowchart TD
    problem["RepairProblem from Rust"] --> solver["Lean Solver proposes a candidate"]
    solver --> verify["Lean Verification checks the candidate"]
    verify -->|Rust supplies a requested statistic| problem
    verify -->|Verified repair| admit{"Do the Linalg and floating-point checks pass?"}
    verify -->|Rejected| skip["Skip this rewrite"]
    admit -->|No| skip
    admit -->|Yes| rewrite["Rewrite the Linalg reduction"]
```

### Native build

The native build targets Apple Silicon macOS and glibc Linux on arm64 or x86-64. The Linux build has been verified on arm64. Put a C compiler, `nm`, and Elan on `PATH`. Install the Lean toolchain specified in [lean-toolchain](../crates/neptune-cas/lean/lean-toolchain) before building.

```sh
elan toolchain install leanprover/lean4:v4.36.0
```

Cargo builds a static archive from the FFI entry and its transitive imports. The C bridge initializes the Lean runtime and passes each request and reply across the Rust boundary. [Cargo build](../crates/neptune-cas/build.rs) · [C bridge](../crates/neptune-cas/lean/Runtime/bridge.c)
